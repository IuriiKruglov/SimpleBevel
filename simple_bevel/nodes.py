# SPDX-License-Identifier: GPL-3.0-or-later
# Simple Bevel - (c) 2026 Iurii Kruglov & Claude
"""Node groups: the shader that draws the bevel and the modifier that numbers the faces for it."""

import bpy

from .core import BLEND, SLOTS

SHADER = 'Simple Bevel'
ENTRY = 'Simple Bevel Entry'
LOOKUP = 'Simple Bevel Lookup'
READ = 'Simple Bevel Read '
MODIFIER = 'Simple Bevel Index'
IMAGE = 'Simple Bevel Data'
FACE_ATTR = 'sb_face'

WIDTH = 1024                # texels per row of the data image
UNIT = 1024.0               # Eevee before 5.0 clips texels at 65504, so large numbers are stored divided by this
REGIONS = (('objects', 3), ('faces', 3), ('grid', 1), ('lists', SLOTS // 4), ('segments', 5))
GROUPS = (SHADER, ENTRY, *(READ + name for name, _ in REGIONS), LOOKUP)
LAYOUT = 3                  # goes up when nodes and tables of older versions no longer fit together


# ------------------------------------------------------------------------------------------------
# helpers

def add_socket(tree, name, kind, output=False):
    if hasattr(tree, 'interface'):                      # 4.0+
        way = 'OUTPUT' if output else 'INPUT'
        have = [s for s in tree.interface.items_tree if s.item_type == 'SOCKET' and s.in_out == way and s.name == name]
        return have[0] if have else tree.interface.new_socket(name=name, in_out=way, socket_type=kind)
    pool = tree.outputs if output else tree.inputs
    return pool.get(name) or pool.new(kind, name)


class Net:
    """Tiny expression builder, keeps the maths below readable.

    Cycles before 5.1 compiles nodes in the order they were created, so a node is never older than the
    one feeding it. Sockets of different types are only linked inside the small Read groups, every such
    link adds a hidden conversion node that would hold up the rest of its group."""

    def __init__(self, tree):
        self.tree = tree
        self.depth = {}
        self.rows = {}
        self.gin = self.node('NodeGroupInput')

    def node(self, kind, **props):
        n = self.tree.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        n.hide = kind not in {'NodeGroupInput', 'NodeGroupOutput'}
        self._place(n, 0)
        return n

    def _place(self, n, depth):
        row = self.rows.get(depth, 0)
        self.rows[depth] = row + 1
        self.depth[n.name] = depth
        n.location = (depth * 190, -row * 42)

    def plug(self, node, socket, value):
        if value is None:
            return
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
            d = self.depth.get(value.node.name, 0) + 1
            if d > self.depth[node.name]:
                self._place(node, d)
        else:
            socket.default_value = value

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.node('ShaderNodeMath', operation=op, use_clamp=clamp)
        for s, v in zip(n.inputs, (a, b, c)):
            self.plug(n, s, v)
        return n.outputs[0]

    def vec(self, op, a, b=None, c=None):
        n = self.node('ShaderNodeVectorMath', operation=op)
        for s, v in zip(n.inputs, (a, b, c)):
            self.plug(n, s, v)
        return n.outputs['Value' if op in {'DOT_PRODUCT', 'LENGTH'} else 'Vector']

    def scaled(self, v, f, plus=None):
        """v * f, or v * f + plus"""
        n = self.node('ShaderNodeVectorMath', operation='SCALE')
        self.plug(n, n.inputs[0], v)
        self.plug(n, n.inputs['Scale'], f)
        return self.vec('ADD', n.outputs['Vector'], plus) if plus is not None else n.outputs['Vector']

    def split(self, v):
        n = self.node('ShaderNodeSeparateXYZ')
        self.plug(n, n.inputs[0], v)
        return n.outputs

    def join(self, x, y, z=0.0):
        n = self.node('ShaderNodeCombineXYZ')
        for s, v in zip(n.inputs, (x, y, z)):
            self.plug(n, s, v)
        return n.outputs[0]

    def group(self, tree, **inputs):
        n = self.node('ShaderNodeGroup', node_tree=tree)
        for k, v in inputs.items():
            self.plug(n, n.inputs[k], v)
        return n

    def decoy(self):
        """Baking looks for an image inside group nodes too. It takes the first texture node it meets,
        so this one keeps the data image from ever becoming a bake target."""
        n = self.node('ShaderNodeTexChecker', label='not a bake target')
        n.location.y += 200

    def finish(self, **outputs):
        out = self.node('NodeGroupOutput')
        for k, v in outputs.items():
            self.plug(out, out.inputs[k], v)


def _fresh(name, kind):
    """An empty group. Sockets that are there already stay, so that everything linked to them stays linked."""
    tree = bpy.data.node_groups.get(name)
    if tree is None or tree.bl_idname != kind or tree.library:
        tree = bpy.data.node_groups.new(name, kind)
    tree.nodes.clear()
    return tree


# ------------------------------------------------------------------------------------------------
# reading the data image

def data_image():
    img = bpy.data.images.get(IMAGE)
    if img is None:
        img = bpy.data.images.new(IMAGE, WIDTH, 8, alpha=True, float_buffer=True, is_data=True)
        img.alpha_mode = 'CHANNEL_PACKED'
        img.use_half_precision = False
    return img


def _build_lookup():
    """Everything that changes with the data or the settings lives in one place."""
    tree = _fresh(LOOKUP, 'ShaderNodeTree')
    net = Net(tree)
    out = {}
    for name in [r[0] for r in REGIONS] + ['row', 'soft']:
        add_socket(tree, name, 'NodeSocketFloat', True)
        out[name] = net.node('ShaderNodeValue', name=name, label=name).outputs[0]
    net.finish(**out)
    return tree


def _build_reader(image, lookup, region):
    """Group that reads record `Index` of a region: texel k comes out as Vk (rgb) and Fk (alpha)."""
    stride = dict(REGIONS)[region]
    per_row = WIDTH // stride
    tree = _fresh(READ + region, 'ShaderNodeTree')
    add_socket(tree, 'Index', 'NodeSocketFloat')
    for k in range(stride):
        add_socket(tree, 'V%d' % k, 'NodeSocketVector', True)
        add_socket(tree, 'F%d' % k, 'NodeSocketFloat', True)
    net = Net(tree)
    net.decoy()
    index = net.gin.outputs['Index']
    if region in {'lists', 'segments'}:                 # their numbers come from the image as well
        index = net.math('MULTIPLY', index, UNIT)
    look = net.group(lookup)
    y = net.math('FLOOR', net.math('DIVIDE', net.math('ADD', index, 0.5), per_row))
    x = net.math('MULTIPLY_ADD', y, -per_row, index)
    u = net.math('MULTIPLY_ADD', x, stride / WIDTH, 0.5 / WIDTH)
    v = net.math('MULTIPLY_ADD', y, look.outputs['row'], look.outputs[region])
    uv = net.join(u, v)
    out = {}
    for k in range(stride):
        at = net.vec('ADD', uv, (k / WIDTH, 0.0, 0.0)) if k else uv
        t = net.node('ShaderNodeTexImage', interpolation='Closest', extension='EXTEND', image=image)
        net.plug(t, t.inputs['Vector'], at)
        out['V%d' % k], out['F%d' % k] = t.outputs['Color'], t.outputs['Alpha']
    net.finish(**out)
    return tree


# ------------------------------------------------------------------------------------------------
# the bevel itself

def _build_entry(reader, lookup):
    """Adds one segment to the running sum. Pieces with the same far side don't add up: the strongest one
    sets how much of that side is seen (K), its direction is an average (N / W) the strongest dominates."""
    tree = _fresh(ENTRY, 'ShaderNodeTree')
    state = (('Sum', 'Vector'), ('N', 'Vector'), ('W', 'Float'), ('K', 'Float'), ('Side', 'Float'))
    for name, kind in (('ID', 'Float'), ('P', 'Vector')) + state:
        add_socket(tree, name, 'NodeSocket' + kind)
    for name, kind in state:
        add_socket(tree, name, 'NodeSocket' + kind, True)
    net = Net(tree)
    net.decoy()
    g = net.gin.outputs
    look = net.group(lookup)
    # The previous entry is mixed into the index far below its precision. Without that Cycles before 5.1
    # reads the records of all entries at once and has no stack left for anything else.
    r = net.group(reader, Index=net.math('MULTIPLY_ADD', g['K'], 1e-9, g['ID'])).outputs
    a, wa, e, dw, na, side, dn, bend, dirn, base = (r[k] for k in range(10))
    # closest point on the segment, distance to it and how far into the band we are
    v = net.vec('SUBTRACT', g['P'], a)
    s = net.math('DIVIDE', net.vec('DOT_PRODUCT', v, e), net.vec('DOT_PRODUCT', e, e), clamp=True)
    q = net.vec('SUBTRACT', v, net.scaled(e, s))
    d = net.vec('LENGTH', q)
    w = net.math('MULTIPLY_ADD', s, dw, wa)
    c = net.math('SUBTRACT', 1.0, net.math('DIVIDE', d, w), clamp=True)
    # a line (base 0) counts straight ahead and not at all behind, a corner (base up to 1) near a surface
    x = net.vec('DOT_PRODUCT', q, dirn)
    x = net.math('MAXIMUM', x, net.math('MULTIPLY', x, net.math('MULTIPLY', base, -1.0)))
    m = net.math('DIVIDE', x, net.math('MULTIPLY_ADD', net.math('SUBTRACT', w, d), base, d), clamp=True)
    c = net.math('MULTIPLY', c, net.math('ABSOLUTE', net.math('SUBTRACT', base, m)))
    # profile: 0 = round arc, 1 = soft start like the stock Bevel node
    smooth = net.math('MULTIPLY', net.math('MULTIPLY', c, c), net.math('MULTIPLY_ADD', c, -0.5, 1.5))
    c = net.math('MULTIPLY_ADD', net.math('SUBTRACT', smooth, c), look.outputs['soft'], c)
    # weight that tilts the normal evenly across the band, half way at the edge itself
    k = net.math('DIVIDE', c, net.math('MULTIPLY_ADD', net.math('SUBTRACT', 1.0, c), bend, 1.0))
    n = net.scaled(dn, s, na)
    same = net.math('COMPARE', side, g['Side'], 0.25)
    done = net.math('MULTIPLY', net.math('DIVIDE', g['K'], g['W']), net.math('SUBTRACT', 1.0, same))
    total = net.scaled(g['N'], done, g['Sum'])
    weight = net.math('POWER', net.math('ADD', k, 1e-3), BLEND)      # never so small that K / W overflows
    net.finish(Sum=total, N=net.scaled(n, weight, net.scaled(g['N'], same)),
               W=net.math('MULTIPLY_ADD', g['W'], same, weight),
               K=net.math('MAXIMUM', k, net.math('MULTIPLY', g['K'], same)), Side=side)
    return tree


def _build_shader(readers, entry):
    tree = _fresh(SHADER, 'ShaderNodeTree')
    s = add_socket(tree, 'Normal', 'NodeSocketVector')
    s.hide_value = True
    add_socket(tree, 'Normal', 'NodeSocketVector', True)
    net = Net(tree)
    net.decoy()
    at = net.node('ShaderNodeAttribute', attribute_type='GEOMETRY', attribute_name=FACE_ATTR)
    ids = net.split(at.outputs['Vector'])
    face = net.group(readers['faces'], Index=ids['X']).outputs
    rows = net.group(readers['objects'], Index=ids['Y']).outputs
    pos = net.node('ShaderNodeTexCoord').outputs['Object']
    P = net.join(*(net.vec('DOT_PRODUCT', pos, rows['V%d' % k]) for k in range(3)))
    # cell of the face, its list of segments
    size = net.split(face['V2'])

    def cell(axis, shift, n):
        x = net.math('FLOOR', net.math('MULTIPLY', net.math('ADD', net.vec('DOT_PRODUCT', P, axis), shift), UNIT))
        return net.math('MAXIMUM', net.math('MINIMUM', x, net.math('SUBTRACT', n, 1.0)), 0.0)
    i, j = cell(face['V0'], face['F0'], size['X']), cell(face['V1'], face['F1'], size['Y'])
    index = net.math('MULTIPLY_ADD', size['Z'], UNIT, net.math('MULTIPLY_ADD', j, size['X'], i))
    ptr = net.split(net.group(readers['grid'], Index=index).outputs['V0'])['X']
    ids = net.group(readers['lists'], Index=ptr).outputs
    slots = []
    for k in range(SLOTS // 4):
        x = net.split(ids['V%d' % k])
        slots += [x['X'], x['Y'], x['Z'], ids['F%d' % k]]
    state = dict(Sum=(0, 0, 0), N=(0, 0, 0), W=0.0, K=0.0, Side=-1.0)
    for slot in slots:
        n = net.group(entry, ID=slot, P=P, **state)
        state = {k: n.outputs[k] for k in state}
    total = net.scaled(state['N'], net.math('DIVIDE', state['K'], state['W']), state['Sum'])
    turn = net.node('ShaderNodeVectorTransform', vector_type='VECTOR', convert_from='OBJECT', convert_to='WORLD')
    net.plug(turn, turn.inputs[0], total)
    geo = net.node('ShaderNodeNewGeometry')
    flip = net.math('MULTIPLY_ADD', geo.outputs['Backfacing'], -2.0, 1.0)
    N = geo.outputs['Normal']
    bevel = net.scaled(turn.outputs[0], flip, N)
    # several thin edges in one spot could tip the normal over, a normal map can't hold that
    low = net.math('MAXIMUM', net.math('SUBTRACT', 0.05, net.vec('DOT_PRODUCT', bevel, N)), 0.0)
    bevel = net.vec('NORMALIZE', net.scaled(N, low, bevel))
    # keep detail of a normal map that was plugged in before
    ref = net.gin.outputs['Normal']
    empty = net.math('LESS_THAN', net.vec('LENGTH', ref), 0.01)
    ref = net.scaled(N, empty, ref)
    net.finish(Normal=net.vec('NORMALIZE', net.vec('ADD', ref, net.vec('SUBTRACT', bevel, N))))
    tree['layout'] = LAYOUT
    return tree


def outdated():
    """Nothing there yet, or made by a version that stored its tables in another way."""
    tree = bpy.data.node_groups.get(SHADER)
    return tree is None or bpy.data.images.get(IMAGE) is None or tree.get('layout') != LAYOUT


def shader_group(rebuild=False):
    tree = bpy.data.node_groups.get(SHADER)
    if tree is not None and not rebuild:
        return tree
    image = data_image()
    lookup = _build_lookup()
    readers = {name: _build_reader(image, lookup, name) for name, _ in REGIONS}
    return _build_shader(readers, _build_entry(readers['segments'], lookup))


# ------------------------------------------------------------------------------------------------
# numbering the faces of the final mesh

def index_group():
    tree = bpy.data.node_groups.get(MODIFIER)
    if tree is not None:
        return tree
    tree = _fresh(MODIFIER, 'GeometryNodeTree')
    if hasattr(tree, 'is_modifier'):
        tree.is_modifier = True
    add_socket(tree, 'Geometry', 'NodeSocketGeometry')
    add_socket(tree, 'First Face', 'NodeSocketFloat')
    add_socket(tree, 'Object', 'NodeSocketFloat')
    add_socket(tree, 'Geometry', 'NodeSocketGeometry', True)
    net = Net(tree)
    g = net.gin.outputs
    store = net.node('GeometryNodeStoreNamedAttribute', data_type='FLOAT_VECTOR', domain='FACE')
    store.inputs['Name'].default_value = FACE_ATTR
    value = [s for s in store.inputs if s.name == 'Value' and s.type == 'VECTOR'][0]
    index = net.node('GeometryNodeInputIndex').outputs[0]
    net.plug(store, value, net.join(net.math('ADD', index, g['First Face']), g['Object'], 1.0))
    net.plug(store, store.inputs['Geometry'], g['Geometry'])
    net.finish(Geometry=store.outputs['Geometry'])
    return tree


def input_ids(tree):
    """Identifiers of the modifier inputs by name."""
    if hasattr(tree, 'interface'):
        return {s.name: s.identifier for s in tree.interface.items_tree
                if s.item_type == 'SOCKET' and s.in_out == 'INPUT'}
    return {s.name: s.identifier for s in tree.inputs}


def set_input(mod, ident, value):
    if hasattr(mod, 'properties'):                      # 5.2+
        getattr(mod.properties.inputs, ident).value = value
    else:
        mod[ident] = value


def get_input(mod, ident):
    try:
        if hasattr(mod, 'properties'):
            return getattr(mod.properties.inputs, ident).value
        return mod[ident]
    except (AttributeError, KeyError):
        return None
