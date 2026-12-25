# SPDX-License-Identifier: GPL-3.0-or-later
# Simple Bevel - (c) 2026 Iurii Kruglov & Claude
"""Bevel mode: hooks the bevel into objects and materials, keeps it up to date, takes it all out again.

Objects are solved one by one, except those that share a bevel group and lie next to each other: they are
solved together, as if they were one mesh."""

import json
import math
import time
import traceback
import zlib

import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import core, nodes, store, tables

LINKS = 'simple_bevel_links'            # on our node: which connections it replaced
STAND_IN = 'Simple Bevel Preview'       # material for objects that have none
DELAY = 0.12                            # seconds of quiet before the bevel is rebuilt, more for heavy meshes

cache = {}                              # object name -> Entry
teams = {}                              # names of objects solved together -> Team
dirty = set()
shown = []                              # what the overlay draws: (object name, Result)
version = 0                             # goes up with every new result, the overlay watches it
problem = ''
baking = False                          # while our own bake is under way nothing may change
_again = False
_last = 0.0
_cost = 0.0                             # how long the last rebuild took
_undone = False                         # undo or redo happened, deleted groups may have members again
_selection = None


class Entry:
    """One object the way it was last seen."""
    __slots__ = ('surface', 'shape', 'look', 'group', 'members', 'boxes', 'result')


class Team:
    """Objects solved together and what came out."""
    __slots__ = ('topo', 'shape', 'frames', 'look', 'results')


# ------------------------------------------------------------------------------------------------
# which objects

def settings(scene=None):
    return (scene or bpy.context.scene).simple_bevel


def usable(ob, scene):
    return (ob is not None and ob.type == 'MESH' and ob.library is None and ob.data.library is None
            and scene.objects.get(ob.name) == ob)


def listed(scene):
    seen, out = set(), []
    for it in settings(scene).objects:
        if usable(it.object, scene) and it.object.name not in seen:
            seen.add(it.object.name)
            out.append(it.object)
    return out


def is_listed(ob, scene):
    return any(it.object == ob for it in settings(scene).objects)


def companions(objects, scene):
    """The other visible objects with geometry in the same bevel groups. A group only works as a whole."""
    names = {g.uid for g in settings(scene).groups}
    out = list(objects)
    seen, has = set(out), {}
    for ob in scene.objects:
        if usable(ob, scene) and (ob in seen or ob.visible_get()):
            uids = names.intersection(store.group_ids(ob.data))
            if uids:
                has[ob] = uids
    at = 0
    while at < len(out):
        mine = has.get(out[at], set())
        for ob, uids in has.items():
            if ob not in seen and uids & mine:
                seen.add(ob)
                out.append(ob)
        at += 1
    return out


# ------------------------------------------------------------------------------------------------
# materials

def _is_ours(node):
    return node.type == 'GROUP' and node.node_tree is not None and node.node_tree.name == nodes.SHADER


def _normal_sockets(tree):
    """Normal inputs of everything that reflects light in this tree."""
    for n in tree.nodes:
        if not (n.bl_idname.startswith('ShaderNodeBsdf')
                or n.bl_idname in {'ShaderNodeSubsurfaceScattering', 'ShaderNodeEeveeSpecular'}):
            continue
        for s in n.inputs:
            if s.name == 'Normal':
                yield n, s
            elif s.name in {'Coat Normal', 'Clearcoat Normal', 'Clear Coat Normal'}:
                amount = next((i for i in n.inputs if i.name in {'Coat Weight', 'Clearcoat', 'Clear Coat'}), None)
                if s.is_linked or (amount and (amount.is_linked or amount.default_value > 0)):
                    yield n, s


def _source(socket):
    return socket.links[0].from_socket if socket.is_linked else None


def _skip_stock_bevel(source):
    """A Bevel node that is already plugged in would round everything twice: go around it."""
    seen = 0
    while source is not None and seen < 50:
        n, seen = source.node, seen + 1
        if n.type == 'REROUTE':
            up = _source(n.inputs[0])
            if up is None:
                return None
            probe = up
            while probe is not None and probe.node.type == 'REROUTE':
                probe = _source(probe.node.inputs[0])
            if probe is None or probe.node.type != 'BEVEL':
                return source
            source = probe
        elif n.type == 'BEVEL':
            source = _source(n.inputs['Normal'])
        else:
            return source
    return source


def _sub_trees(tree, seen):
    # keyed by address: the trees inside materials all carry the same name
    if tree is None or tree.library is not None or tree.as_pointer() in seen:
        return
    if tree.name in nodes.GROUPS:
        return
    seen[tree.as_pointer()] = tree
    for n in tree.nodes:
        if n.type == 'GROUP' and n.node_tree is not None:
            _sub_trees(n.node_tree, seen)


def _material_tree(mat):
    if mat is None or mat.library is not None:
        return None
    if mat.node_tree is None or (bpy.app.version < (5, 0) and not mat.use_nodes):
        mat.use_nodes = True
        mat[LINKS] = 'use_nodes'
    return mat.node_tree


def _absolute(node):
    x, y = node.location
    while node.parent:
        node = node.parent
        x, y = x + node.location.x, y + node.location.y
    return x, y


def hook_tree(tree):
    """Put the bevel in front of every shader's Normal input. Safe to call again and again."""
    groups = {}
    for node, sock in list(_normal_sockets(tree)):
        src = _source(sock)
        if src is not None and _is_ours(src.node):
            continue
        groups.setdefault(src.path_from_id() if src else '', []).append((node, sock, src))
    if groups:
        active = tree.nodes.active
        for items in groups.values():
            node, _, src = items[0]
            new = tree.nodes.new('ShaderNodeGroup')
            new.node_tree = nodes.shader_group()
            new.name = nodes.SHADER
            new.label = 'Simple Bevel (temporary)'
            new.use_custom_color, new.color = True, (0.16, 0.30, 0.46)
            new.width = 170
            x, y = _absolute(node)
            new.location = (x - 210, y - 420)
            new.select = False
            feed = _skip_stock_bevel(src)
            links = []
            for n, s, _ in items:
                links.append([n.name, s.identifier, src.node.name if src else None, src.identifier if src else None])
                tree.links.new(new.outputs[0], s)
            if feed is not None:
                tree.links.new(feed, new.inputs[0])
            new[LINKS] = json.dumps(links)
        if tree.nodes.active != active:
            tree.nodes.active = active
    for n in [n for n in tree.nodes if _is_ours(n) and not n.outputs[0].is_linked]:
        tree.nodes.remove(n)                            # somebody plugged in something else instead


def unhook_tree(tree):
    for n in [n for n in tree.nodes if _is_ours(n)]:
        try:
            links = json.loads(n.get(LINKS, '[]'))
        except ValueError:
            links = []
        held = {(l.to_node.name, l.to_socket.identifier) for l in n.outputs[0].links}
        tree.nodes.remove(n)
        for to_node, to_id, from_node, from_id in links:
            if (to_node, to_id) not in held or from_node is None:
                continue
            a, b = tree.nodes.get(from_node), tree.nodes.get(to_node)
            src = next((s for s in a.outputs if s.identifier == from_id), None) if a else None
            dst = next((s for s in b.inputs if s.identifier == to_id), None) if b else None
            if src and dst:
                tree.links.new(src, dst)


def _hook_materials(ob):
    me = ob.data
    if not any(sl.material for sl in ob.material_slots) and not me.simple_bevel.stand_in:
        mat = bpy.data.materials.get(STAND_IN) or bpy.data.materials.new(STAND_IN)
        if len(ob.material_slots):
            ob.material_slots[0].material = mat
            me.simple_bevel.stand_in = 'FILLED'
        else:
            me.materials.append(mat)
            me.simple_bevel.stand_in = 'ADDED'
    trees = {}
    for sl in ob.material_slots:
        _sub_trees(_material_tree(sl.material), trees)
    return trees


def _drop_stand_in(ob):
    me = ob.data
    how, me.simple_bevel.stand_in = me.simple_bevel.stand_in, ''
    if not how:
        return
    for i in reversed(range(len(ob.material_slots))):
        sl = ob.material_slots[i]
        if sl.material is not None and sl.material.name == STAND_IN:
            if how == 'ADDED' and len(me.materials) == 1:
                me.materials.clear()
            else:
                sl.material = None


# ------------------------------------------------------------------------------------------------
# modifier

def _our_modifiers(ob):
    return [m for m in ob.modifiers if m.type == 'NODES' and m.node_group is not None
            and m.node_group.name == nodes.MODIFIER]


def _hook_modifier(ob):
    """Numbers the faces of the finished mesh, so it has to stay behind everything that adds faces."""
    mine = _our_modifiers(ob)
    for m in mine[1:]:
        ob.modifiers.remove(m)
    if mine:
        m = mine[0]
    else:
        active = ob.modifiers.active
        m = ob.modifiers.new('Simple Bevel', 'NODES')
        m.node_group = nodes.index_group()
        m.show_expanded = False
        if active is not None:
            ob.modifiers.active = active
    at = ob.modifiers.find(m.name)
    after = [k for k in range(at + 1, len(ob.modifiers)) if not getattr(ob.modifiers[k], 'use_pin_to_last', False)]
    if after:
        ob.modifiers.move(at, after[-1])
    return m


def render_differs(ob):
    """Modifiers that make the baked mesh another one than the mesh on screen."""
    return [m.name for m in ob.modifiers
            if m.show_viewport != m.show_render
            or (m.type in {'SUBSURF', 'MULTIRES'} and m.levels != m.render_levels)]


# ------------------------------------------------------------------------------------------------
# switching on and off

def edit_layers(me):
    import bmesh
    bm = bmesh.from_edit_mesh(me)
    made = False
    for name, coll in ((store.WIDTH, bm.edges.layers.float), (store.FLAT, bm.edges.layers.int),
                       (store.GROUP, bm.faces.layers.int)):
        if coll.get(name) is None:
            coll.new(name)
            made = True
    if made:
        bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)


def add_objects(objects, scene):
    """Object mode only. Returns how many saved edges or faces could not be found again."""
    st = settings(scene)
    lost = 0
    for ob in objects:
        if not is_listed(ob, scene):
            it = st.objects.add()
            it.object, it.name = ob, ob.name
            lost += attach(ob) if st.enabled else 0
    return lost


def attach(ob):
    me = ob.data
    lost = 0
    if not store.has_layers(me):
        me.simple_bevel.was_active = me.attributes.active.name if me.attributes.active else ''
        lost = store.load(me, me.simple_bevel.saved)
    else:
        store.ensure_layers(me)
    _hook_modifier(ob)
    for tree in _hook_materials(ob).values():
        hook_tree(tree)
    dirty.add(ob.name)
    return lost


def detach(ob, scene):
    """Take one object out, everybody else stays."""
    for m in _our_modifiers(ob):
        ob.modifiers.remove(m)
    me = ob.data
    rest = [o for o in listed(scene) if o != ob]
    if not any(o.data == me for o in rest):
        if store.has_layers(me):
            me.simple_bevel.saved = store.save(me, known_groups())
            store.drop_layers(me, me.simple_bevel.was_active)
        _drop_stand_in(ob)
    used = {}
    for o in rest:
        for sl in o.material_slots:
            if sl.material is not None:
                _sub_trees(sl.material.node_tree, used)
    mine = {}
    for sl in ob.material_slots:
        if sl.material is not None:
            _sub_trees(sl.material.node_tree, mine)
    for key, tree in mine.items():
        if key not in used:
            unhook_tree(tree)
    cache.pop(ob.name, None)
    objects = settings(scene).objects
    for i in reversed(range(len(objects))):
        if objects[i].object == ob:
            objects.remove(i)


def known_groups():
    return {g.uid for scene in bpy.data.scenes for g in scene.simple_bevel.groups}


def enable(context, edited=()):
    """Works on the selected objects and everything that shares a bevel group with them. With nothing selected
    it takes the objects of the last time."""
    scene = context.scene
    for other in bpy.data.scenes:
        if other != scene and other.simple_bevel.enabled:
            disable(context)
            break
    st = settings(scene)
    clean_list(scene)
    picked = [ob for ob in dict.fromkeys([*edited, *context.selected_objects]) if ob.type == 'MESH']
    fit = [ob for ob in picked if usable(ob, scene)]
    if not fit:
        fit = listed(scene)
    st.objects.clear()
    st.enabled = True
    cache.clear()
    teams.clear()
    nodes.shader_group(rebuild=True)
    lost = add_objects(companions(fit, scene), scene)
    refresh(context, True)
    return lost, len([ob for ob in picked if not usable(ob, scene)])


def disable(context):
    """Sweep the whole file, so copies made while the mode was on are cleaned as well."""
    global problem
    for ob in bpy.data.objects:
        if ob.library is None and ob.type == 'MESH':
            for m in _our_modifiers(ob):
                ob.modifiers.remove(m)
            if ob.data.library is None and ob.data.simple_bevel.stand_in:
                _drop_stand_in(ob)
    known = known_groups()
    for me in bpy.data.meshes:
        if me.library is None and store.has_layers(me):
            me.simple_bevel.saved = store.save(me, known)
            store.drop_layers(me, me.simple_bevel.was_active)
    trees = {}
    for mat in bpy.data.materials:
        if mat.library is None and mat.node_tree is not None:
            _sub_trees(mat.node_tree, trees)
    for g in bpy.data.node_groups:
        if g.bl_idname == 'ShaderNodeTree':
            _sub_trees(g, trees)
    for tree in trees.values():
        unhook_tree(tree)
    for mat in bpy.data.materials:
        if mat.library is None and mat.get(LINKS) == 'use_nodes':
            del mat[LINKS]
            mat.use_nodes = False
    for name in (*nodes.GROUPS, nodes.MODIFIER):
        g = bpy.data.node_groups.get(name)
        if g is not None:
            bpy.data.node_groups.remove(g)
    img = bpy.data.images.get(nodes.IMAGE)
    if img is not None:
        bpy.data.images.remove(img)
    mat = bpy.data.materials.get(STAND_IN)
    if mat is not None:
        bpy.data.materials.remove(mat)
    for scene in bpy.data.scenes:
        scene.simple_bevel.enabled = False
        scene.simple_bevel.bin.clear()
        clean_list(scene)
    cache.clear()
    teams.clear()
    dirty.clear()
    forget_selection()
    problem = ''
    _show([])


def clean_list(scene):
    """Forget objects that were deleted meanwhile."""
    st = settings(scene)
    for i in reversed(range(len(st.objects))):
        ob = st.objects[i].object
        if ob is None or scene.objects.get(ob.name) != ob:
            st.objects.remove(i)
        elif st.objects[i].name != ob.name:
            st.objects[i].name = ob.name


# ------------------------------------------------------------------------------------------------
# keeping the bevel up to date

def _read(ob, dg):
    """Look at the finished mesh of an object, or None while it is hidden or not evaluated yet."""
    oe = ob.evaluated_get(dg)
    me = oe.to_mesh()
    if me is None:
        return None
    try:
        if len(me.polygons) and me.attributes.get(nodes.FACE_ATTR) is None:
            return None
        s = core.Surface(me, ob.matrix_world, store.NAMES)
    finally:
        oe.to_mesh_clear()
    e = Entry()
    e.surface, e.group, e.result = s, s.group, None
    e.shape, e.look = s.digests()
    e.members = dict(zip(*(x.tolist() for x in np.unique(s.group[s.group != 0], return_counts=True))))
    e.boxes = {}
    if e.members:
        of, at = s.group[s.lf], s.co[s.lv] @ s.R.T + s.T
        for uid in e.members:
            p = at[of == uid]
            e.boxes[uid] = p.min(0), p.max(0)
    return e


def _teams(names, shared, reach):
    """Split the objects into sets that have to be solved together: they have a bevel group in common and
    lie close enough to touch."""
    a, b = [], []
    for uid in shared:
        k = [i for i, n in enumerate(names) if uid in cache[n].boxes]
        if len(k) > 1:
            lo, hi = (np.array([cache[names[i]].boxes[uid][q] for i in k]) for q in (0, 1))
            i, j = np.nonzero(((lo[:, None] - reach <= hi[None]) & (lo[None] - reach <= hi[:, None])).all(2))
            a += [k[x] for x in i]
            b += [k[x] for x in j]
    label = core._components(len(names), np.array(a, np.int64), np.array(b, np.int64))
    out = {}
    for n, t in zip(names, label.tolist()):
        out.setdefault(t, []).append(n)
    return [tuple(t) for t in out.values()]


def _solve(names, st, widths, base):
    """Bring one team up to date."""
    entries = [cache[n] for n in names]
    used = sorted({u for e in entries for u in e.members if u in widths})
    look = (tuple(e.look for e in entries), st.width, st.angle, base, tuple((u, widths[u]) for u in used))
    shape = tuple(e.shape for e in entries)

    def width_of(groups):
        out = np.full(len(groups), base)
        for u in used:
            out[groups == u] = widths[u]
        return out
    for e in entries:                                   # faces of deleted groups are in no group
        e.surface.group = np.where(np.isin(e.group, used), e.group, 0)
        e.surface.set_clubs(width_of)
        shape += (zlib.crc32(e.surface.group.tobytes()), zlib.crc32(e.surface.club.tobytes()))
    s, frames = entries[0].surface, None
    if len(entries) > 1:
        frames = np.array([np.c_[s.R.T @ e.surface.R, s.R.T @ (e.surface.T - s.T)] for e in entries])
    old = teams.get(names)
    same = old is not None and old.shape == shape
    if same and frames is not None:                     # moved together is not moved at all
        same = bool((np.abs(old.frames - frames) < (3e-6, 3e-6, 3e-6, 2e-5)).all())
    if not same or old.look != look:
        if len(entries) > 1:
            s = core.Surface.join([e.surface for e in entries])
            s.set_clubs(width_of)
        new = teams[names] = Team()
        new.shape, new.look, new.frames = shape, look, frames
        new.topo = old.topo if same else core.Topology(s)
        new.results = core.solve(s, new.topo, st.width, math.cos(st.angle), width_of)
    for e, r in zip(entries, teams[names].results):
        e.result = r


def refresh(context=None, everything=False):
    """Rebuild whatever changed and hand it to the shader."""
    global _again, problem
    context = context or bpy.context
    scene = context.scene
    st = settings(scene)
    if not st.enabled:
        return False
    upload = everything or _again
    _again = False
    objects = listed(scene)
    trees = {}
    if _undone:
        from . import bake
        bake.sweep()
    if nodes.outdated():
        nodes.shader_group(rebuild=True)
        upload = True
    for ob in objects:
        if ob.mode == 'EDIT':
            edit_layers(ob.data)
        elif not store.has_layers(ob.data) and ob.mode == 'OBJECT':
            store.load(ob.data, ob.data.simple_bevel.saved)
        if not _our_modifiers(ob) or ob.modifiers[-1] != _our_modifiers(ob)[0]:
            _hook_modifier(ob)
            dirty.add(ob.name)
        trees.update(_hook_materials(ob))
    for tree in trees.values():
        hook_tree(tree)

    dg = context.evaluated_depsgraph_get()
    for ob in objects:
        if everything or ob.name in dirty or ob.name not in cache:
            e = _read(ob, dg)
            if e is not None:
                cache[ob.name] = e
    dirty.clear()
    names = {ob.name for ob in objects}
    for gone in [n for n in cache if n not in names]:
        del cache[gone]
    ready = [ob for ob in objects if ob.name in cache]
    _sort_bin(scene, ready)
    widths = {g.uid: g.width if g.crossings else 0.0 for g in st.groups}
    base = st.cross_width if st.crossings else 0.0
    reach = max([base, *widths.values()]) or st.width
    found = _teams([ob.name for ob in ready], [u for u, w in widths.items() if w > 0], reach)
    for gone in [t for t in teams if t not in found]:
        del teams[gone]
    for team in found:
        _solve(team, st, widths, base)
    now = [(ob.name, cache[ob.name].result) for ob in ready]
    if len(now) != len(shown) or any(a != c or b is not d for (a, b), (c, d) in zip(now, shown)):
        upload = True
    if upload:
        results = [cache[ob.name].result for ob in ready]
        first = tables.upload(results, st.softness)
        ids = nodes.input_ids(nodes.index_group())
        for k, ob in enumerate(ready):
            m = _our_modifiers(ob)[0]
            moved = False
            for name, value in (('First Face', float(first[k])), ('Object', float(k))):
                if nodes.get_input(m, ids[name]) != value:
                    nodes.set_input(m, ids[name], value)
                    moved = True
            if moved:
                ob.update_tag()
        _show(now)
    problem = ''
    return upload


def _move_group(source, index, target):
    old, new = source[index], target.add()
    for k in ('uid', 'name', 'width', 'crossings'):
        setattr(new, k, getattr(old, k))
    source.remove(index)


def bury(scene, index):
    st = settings(scene)
    _move_group(st.groups, index, st.bin)
    st.active = max(min(st.active, len(st.groups) - 1), 0)
    touch([])


def _sort_bin(scene, ready):
    """Undo in edit mode only brings back the edited mesh, not the list of groups. So deleted groups wait in
    a bin: they return when faces carry their number again, and are forgotten when edit mode is left."""
    global _undone
    st = settings(scene)
    if len(st.bin):
        edited = [ob for ob in ready if ob.mode == 'EDIT']
        if _undone:
            back = {u for ob in edited for u in cache[ob.name].members}
            for i in reversed(range(len(st.bin))):
                if st.bin[i].uid in back:
                    _move_group(st.bin, i, st.groups)
        if not edited:
            for ob in ready:
                for g in st.bin:
                    if g.uid in cache[ob.name].members:
                        store.fill_group(ob.data, 0, g.uid)
            st.bin.clear()
    _undone = False


def _show(items):
    global version
    shown[:] = items
    version += 1
    redraw()


def redraw():
    wm = getattr(bpy.context, 'window_manager', None)
    for win in (wm.windows if wm else ()):
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def set_softness(value):
    look = bpy.data.node_groups.get(nodes.LOOKUP)
    if look is not None and 'soft' in look.nodes:
        look.nodes['soft'].outputs[0].default_value = value


def touch(names=None):
    """Ask for a rebuild soon."""
    global _last
    scene = bpy.context.scene
    if names is None:
        names = [ob.name for ob in listed(scene)]
    dirty.update(names)
    _last = time.monotonic()
    if not bpy.app.background and not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=DELAY)


def busy():
    return baking or any(bpy.app.is_job_running(j) for j in ('RENDER', 'OBJECT_BAKE'))


def _tick():
    global problem, _cost
    if busy():
        return 0.5
    wait = min(max(DELAY, _cost * 0.35), 2.0) - (time.monotonic() - _last)
    if wait > 0:
        return wait
    start = time.monotonic()
    try:
        refresh()
        _cost = time.monotonic() - start
    except Exception as err:                            # never leave a broken timer behind
        problem = str(err) or type(err).__name__
        traceback.print_exc()
        redraw()
    return None


# ------------------------------------------------------------------------------------------------
# what is selected in edit mode

def forget_selection():
    global _selection
    _selection = None


def selection(context=None):
    """What is selected in the meshes being edited, for the panel. Kept until something changes."""
    global _selection
    if _selection is None:
        _selection = _scan(context or bpy.context)
    return _selection


def groups_here(context):
    """Numbers of the groups that hold something of the selection."""
    if context.mode == 'EDIT_MESH':
        return selection(context)['groups']
    return {u for ob in context.selected_objects if ob.name in cache for u in cache[ob.name].members}


def _scan(context):
    import bmesh
    out = dict(edges=0, auto=0, off=0, low=0.0, high=0.0, mean=0.0, open=0, flat=0, faces=0, groups=set(), lines={})
    default, count = settings(context.scene).width, len(settings(context.scene).groups)
    vals = []
    for ob in edited(context):
        me = ob.data
        out['faces'] += me.total_face_sel
        if not me.total_vert_sel:
            continue
        bm = bmesh.from_edit_mesh(me)
        layer = bm.faces.layers.int.get(store.GROUP)
        if layer is not None and count:
            out['groups'].update(f[layer] for f in picked_faces(bm))
        wl, fl = bm.edges.layers.float.get(store.WIDTH), bm.edges.layers.int.get(store.FLAT)
        picked = [e for e in bm.edges if e.select]
        out['edges'] += len(picked)
        if not picked or wl is None:
            continue
        for e in picked:
            w = e[wl]
            if w == 0.0:
                out['auto'] += 1
            elif w < 0.0:
                out['off'] += 1
            vals.append(default if w == 0.0 else max(w, 0.0))
            if e.is_boundary:
                out['open'] += 1
                out['flat'] += bool(fl and e[fl])
        out['lines'][ob.name] = [(e.verts[0].co.copy(), e.verts[1].co.copy()) for e in picked]
    if vals:
        out['low'], out['high'], out['mean'] = min(vals), max(vals), sum(vals) / len(vals)
    return out


def picked_faces(bm):
    """The selected faces. Edges and points selected on their own stand for the faces around them."""
    out = {f for f in bm.faces if f.select}
    for e in bm.edges:
        if e.select and not any(f.select for f in e.link_faces):
            out.update(e.link_faces)
    for v in bm.verts:
        if v.select and not any(e.select for e in v.link_edges):
            out.update(v.link_faces)
    return out


def edited(context):
    """Objects in edit mode that take part, one per mesh."""
    return [o for o in context.objects_in_mode_unique_data
            if o.type == 'MESH' and o.mode == 'EDIT' and is_listed(o, context.scene)]


def paint_edges(context, change):
    """Run change(edge, width_layer, flat_layer) on every selected edge."""
    import bmesh
    names, n = [], 0
    for ob in edited(context):
        me = ob.data
        edit_layers(me)
        bm = bmesh.from_edit_mesh(me)
        wl, fl = bm.edges.layers.float[store.WIDTH], bm.edges.layers.int[store.FLAT]
        for e in bm.edges:
            if e.select:
                change(e, wl, fl)
                n += 1
        bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
        names += [o.name for o in listed(context.scene) if o.data == me]
    forget_selection()
    touch(names)
    return n


# ------------------------------------------------------------------------------------------------
# handlers

@persistent
def on_depsgraph(scene, dg=None):
    st = getattr(scene, 'simple_bevel', None)
    if st is None or not st.enabled or dg is None:
        return
    forget_selection()
    objects, meshes, look = set(), set(), False
    for u in dg.updates:
        idb = u.id
        if isinstance(idb, bpy.types.Object):
            if u.is_updated_geometry or u.is_updated_transform:
                objects.add(idb.name)
        elif isinstance(idb, bpy.types.Mesh):
            meshes.add(idb.name)
        elif isinstance(idb, (bpy.types.Material, bpy.types.ShaderNodeTree)):
            look = True
    hit = [ob.name for ob in listed(scene) if ob.name in objects or ob.data.name in meshes]
    if hit or look:
        touch(hit)


@persistent
def on_history(*_):
    """Undo swaps the data underneath us: trust nothing that was cached."""
    global _again, _undone
    forget_selection()
    if settings().enabled:
        _again = _undone = True
        touch()
    elif shown:
        cache.clear()
        teams.clear()
        _show([])


@persistent
def on_load(*_):
    global _again
    cache.clear()
    teams.clear()
    dirty.clear()
    forget_selection()
    shown.clear()
    if any(s.simple_bevel.enabled for s in bpy.data.scenes):
        _again = True
        touch()


@persistent
def before_bake(ob, *_):
    """Main thread, before the bake job starts: flush pending changes and protect the bake target."""
    if not settings().enabled:
        return
    if dirty and not busy():
        refresh()
    for mat in bpy.data.materials:
        tree = mat.node_tree if mat.library is None else None
        if tree is not None and tree.nodes.active is not None and _is_ours(tree.nodes.active):
            image = next((n for n in tree.nodes if n.type == 'TEX_IMAGE' and n.show_texture), None)
            if image is not None:
                image.select = True                     # 5.0+ only bakes into a node that is selected too
            tree.nodes.active = image or next((n for n in tree.nodes if not _is_ours(n)), None)


HANDLERS = (('depsgraph_update_post', on_depsgraph), ('undo_post', on_history), ('redo_post', on_history),
            ('load_post', on_load), ('object_bake_pre', before_bake))


def register():
    for name, fn in HANDLERS:
        pool = getattr(bpy.app.handlers, name, None)
        if pool is not None and fn not in pool:
            pool.append(fn)


def unregister():
    for name, fn in HANDLERS:
        pool = getattr(bpy.app.handlers, name, None)
        if pool is not None and fn in pool:
            pool.remove(fn)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
