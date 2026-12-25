# SPDX-License-Identifier: GPL-3.0-or-later
# Simple Bevel - (c) 2026 Iurii Kruglov & Claude
"""Bakes the normals: a 32-bit float image for each material and a 16-bit TIFF copy of it next to the .blend.

Cycles does the baking, in a scene of its own that holds nothing but the objects to bake. So nothing has to be
changed in the user's scene, and whatever else is in the file doesn't slow it down.

Several objects often share one image. Blender adds the margin after each of them, right over the texels its
neighbours have baked before. So the bake runs without a margin, and it is added once at the end.

The objects are baked one after the other, in between the window is drawn and Esc is heard. Blender's own
background job is no option: it would be left without its operator, because it bakes another scene."""

import os
import struct
import traceback

import bpy
import numpy as np
from bpy.props import BoolProperty
from bpy.types import Operator

from . import session

NAME = 'Simple Bevel Bake'              # the scene and the image nodes that are there during the bake
MARK = 'simple_bevel_bake'              # on our images: the material they were made for
SOFTWARE = b'Simple Bevel'              # in our files, they are replaced without asking
FLAT = (0.5, 0.5, 1.0, 0.0)             # straight up, and nothing baked here

note = ("", 'NONE')                     # what came out last time, for the panel


# ------------------------------------------------------------------------------------------------
# what to bake

def _materials(ob):
    """Materials that faces of this object use."""
    slots, me = [sl.material for sl in ob.material_slots], ob.data
    if len(slots) < 2 or not len(me.polygons):
        return [m for m in slots if m is not None]
    index = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get('material_index', index)
    used = np.unique(np.clip(index, 0, len(slots) - 1)).tolist()
    return [m for m in dict.fromkeys(slots[i] for i in used) if m is not None]


def plan(scene):
    """Objects to bake for each material, and the ones that are left out with the reason."""
    sets, left, seen = {}, [], set()
    for ob in session.listed(scene):
        me = ob.data
        used = _materials(ob)
        why = None
        if not ob.visible_get():
            why = "hidden"
        elif ob.hide_render:
            why = "disabled in renders"
        elif not len(me.polygons):
            why = "no faces"
        elif not len(me.uv_layers):
            why = "no UV map"
        elif me.simple_bevel.stand_in or not used:
            why = "no material"
        elif any(sl.material is not None and sl.material.library is not None for sl in ob.material_slots):
            why = "linked material"
        if why:
            left.append((ob.name, why))
            continue
        copy = (me, *(sl.material for sl in ob.material_slots))
        if copy not in seen:                            # copies of a mesh would only bake the same again
            seen.add(copy)
            for mat in used:
                sets.setdefault(mat, []).append(ob)
    return sets, left


def file_names(materials):
    """A file name for each material that works on every system."""
    out, taken = {}, set()
    for mat in materials:
        base = "".join('_' if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in mat.name).rstrip(". ") or "_"
        name, n = base, 1
        while name.lower() in taken:
            n += 1
            name = "%s_%d" % (base, n)
        taken.add(name.lower())
        out[mat] = name + ".tif"
    return out


# ------------------------------------------------------------------------------------------------
# before and after

def _image(mat, width, height):
    """The blank image of a material. One from an earlier bake is used again, it may be open in an editor."""
    img = next((i for i in bpy.data.images if i.library is None and i.get(MARK) == mat.name), None)
    if img is not None and (img.source != 'GENERATED' or not img.is_float or img.channels != 4):
        del img[MARK]                                   # the user made something else of it
        img = None
    if img is None:
        img = bpy.data.images.new(mat.name, width, height, alpha=True, float_buffer=True)
        img[MARK] = mat.name
    else:
        img.generated_width, img.generated_height = width, height
    if img.colorspace_settings.name != 'Non-Color':
        try:
            img.colorspace_settings.name = 'Non-Color'
        except TypeError:                               # another colour configuration, the numbers stay the same
            pass
    blank = np.empty((width * height, 4), np.float32)
    blank[:] = FLAT
    img.pixels.foreach_set(blank.ravel())
    return img


def _plug(mat, img):
    """Gives a material the image to bake into. Returns how it was before."""
    nodes = session._material_tree(mat).nodes
    was = (mat.name, nodes.active.name if nodes.active else '',
           next((n.name for n in nodes if n.show_texture), ''), [n.name for n in nodes if n.select])
    for n in nodes:
        n.select = False
    new = nodes.new('ShaderNodeTexImage')
    new.name = new.label = NAME
    new.image = img
    new.select = True
    nodes.active = new
    return was


def _unplug(was):
    name, active, shown, picked = was
    mat = next((m for m in bpy.data.materials if m.name == name and m.library is None), None)
    if mat is None or mat.node_tree is None:
        return
    nodes = mat.node_tree.nodes
    _strip(nodes)
    for n in nodes:
        n.select = n.name in picked
    if shown in nodes:                                  # the texture the viewport shows is remembered apart
        nodes.active = nodes[shown]
    nodes.active = nodes.get(active)


def _strip(nodes):
    for n in [n for n in nodes if n.type == 'TEX_IMAGE' and n.name.startswith(NAME)]:
        nodes.remove(n)


def _stage(scene, objects, samples):
    """The scene to bake in. It shows the objects like the viewport does, the bevel was made for that mesh."""
    if not hasattr(scene, 'cycles'):
        raise RuntimeError("Enable the add-on Cycles Render Engine first")
    new = bpy.data.scenes.new(NAME)
    new[MARK] = True
    for ob in objects:
        new.collection.objects.link(ob)
    new.frame_current, new.frame_subframe = scene.frame_current, scene.frame_subframe
    old, r = scene.render, new.render
    r.engine = 'CYCLES'
    r.threads_mode = old.threads_mode
    if old.threads_mode == 'FIXED':
        r.threads = old.threads
    r.use_simplify, r.simplify_subdivision_render = old.use_simplify, old.simplify_subdivision
    for key in ('device', 'feature_set', 'shading_system', 'sampling_pattern'):
        if hasattr(scene.cycles, key):
            setattr(new.cycles, key, getattr(scene.cycles, key))
    new.cycles.samples = samples
    new.cycles.use_adaptive_sampling = False
    new.cycles.use_denoising = False
    return new


def sweep():
    """Takes out what undo may have brought back from the middle of a bake."""
    if session.baking:
        return
    for mat in bpy.data.materials:
        if mat.library is None and mat.node_tree is not None:
            _strip(mat.node_tree.nodes)
    for scene in [s for s in bpy.data.scenes if s.get(MARK) and len(bpy.data.scenes) > 1]:
        bpy.data.scenes.remove(scene)


class Job:
    """One bake from start to end, step by step. Between the steps only names are kept."""

    def __init__(self, context, sets):
        scene = context.scene
        st, bake = session.settings(scene), scene.render.bake
        self.folder = os.path.dirname(bpy.path.abspath(bpy.data.filepath))
        self.margin, self.was, self.maps, self.todo, self.spare = bake.margin, [], [], [], ''
        self.saved, self.bad = [], []
        self.how = dict(type='NORMAL', margin=0, use_clear=False, use_selected_to_active=False, use_cage=False,
                        target='IMAGE_TEXTURES', save_mode='INTERNAL', normal_space=bake.normal_space,
                        normal_r=bake.normal_r, normal_g=bake.normal_g, normal_b=bake.normal_b)
        ob = context.view_layer.objects.active
        self.mode = ob.mode if ob is not None else 'OBJECT'
        if self.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
            context.view_layer.update()
        session.refresh(context)
        session.baking = True
        try:
            files = file_names(sets)
            objects = list(dict.fromkeys(ob for obs in sets.values() for ob in obs))
            for mat in dict.fromkeys(sl.material for ob in objects for sl in ob.material_slots if sl.material):
                if mat in sets:
                    img = _image(mat, st.bake_width, st.bake_height)
                    self.maps.append((mat.name, img.name, files[mat]))
                else:                                   # no face uses it, but its own images must not be the target
                    img = bpy.data.images.get(self.spare) or bpy.data.images.new(NAME, 4, 4, float_buffer=True)
                    self.spare = img.name
                self.was.append(_plug(mat, img))
            _stage(scene, objects, st.bake_samples)
            self.todo = [ob.name for ob in objects]
            self.count = len(self.todo)
        except Exception:
            self.clean(context)
            raise

    def next(self):
        """What the next step does, or nothing if all is done."""
        if self.todo:
            return "Baking %d of %d: %s" % (self.count - len(self.todo) + 1, self.count, self.todo[0])
        return "Saving %s" % self.maps[0][2] if self.maps else ""

    def step(self, context):
        if not self.todo:
            name = self.maps[0][2]
            try:
                self._save(*self.maps.pop(0))
            except MemoryError:
                self.bad.append("Not enough memory to save %s" % name)
            finally:
                if not self.maps:
                    session.baking = False
            return
        try:
            self._bake(context, self.todo.pop(0))
        except Exception:
            self.clean(context)
            raise
        if not self.todo:
            self.clean(context, False)

    def _bake(self, context, name):
        stage = next(s for s in bpy.data.scenes if s.get(MARK))
        ob = stage.objects[name]
        with context.temp_override(scene=stage, view_layer=stage.view_layers[0], selected_objects=[ob],
                                   active_object=ob, object=ob):
            done = bpy.ops.object.bake('EXEC_DEFAULT', **self.how)
        if 'FINISHED' not in done:
            raise RuntimeError("Blender could not bake %s" % name)

    def clean(self, context, last=True):
        """Puts everything back, only the images stay."""
        for was in self.was:
            _unplug(was)
        spare = bpy.data.images.get(self.spare)
        if spare is not None:
            self._look_away(context, spare)
            bpy.data.images.remove(spare)
        for scene in [s for s in bpy.data.scenes if s.get(MARK)]:
            bpy.data.scenes.remove(scene)
        if last:
            session.baking = False
        if self.mode != 'OBJECT' and context.view_layer.objects.active is not None:
            bpy.ops.object.mode_set(mode=self.mode)

    def _look_away(self, context, spare):
        """Blender shows what it bakes in an open image editor. That should not be the spare image."""
        for win in context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == 'IMAGE_EDITOR' and area.spaces.active.image == spare:
                    area.spaces.active.image = bpy.data.images.get(self.maps[0][1]) if self.maps else None

    def _save(self, mat, name, file):
        """Margin and file of one image."""
        img = bpy.data.images.get(name)
        if img is None:
            self.bad.append("The image of %s is gone" % mat)
            return
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(-1, 4)
        baked = (px[:, 3] > 0) & np.isfinite(px).all(1)
        if not baked.any():
            self.bad.append("Nothing was baked for %s, its UVs are outside of 0 to 1" % mat)
            return
        px[~baked] = FLAT
        spread(px, baked, w, h, self.margin)
        img.pixels.foreach_set(px.ravel())
        img.update()
        try:
            write_tiff(os.path.join(self.folder, file), px, w, h)
            self.saved.append(file)
        except OSError as err:
            self.bad.append("Could not save %s: %s" % (file, err.strerror or err))


# ------------------------------------------------------------------------------------------------
# pixels

def spread(px, baked, w, h, steps):
    """The margin: grows the baked texels outwards ring by ring, each texel is the mean of its neighbours
    in the rings before. px is (w * h, 4), row by row."""
    row = w + 2                                         # one texel of border, so that nothing wraps around
    full = np.zeros((h + 2, row), bool)
    full[1:-1, 1:-1] = baked.reshape(h, w)
    full = full.ravel()
    inside = np.zeros((h + 2, row), bool)
    inside[1:-1, 1:-1] = True
    inside = inside.ravel()
    steps_to = np.array([-1, 1, -row, row, -row - 1, -row + 1, row - 1, row + 1])
    weight = np.array([2, 2, 2, 2, 1, 1, 1, 1], np.float32)

    def flat(k):                                        # number without the border
        return (k // row - 1) * w + k % row - 1
    last = np.flatnonzero(full)
    for _ in range(int(steps)):
        near = np.zeros(len(full), bool)
        for d in steps_to:
            near[last + d] = True
        ring = np.flatnonzero(near & inside & ~full)
        if not len(ring):
            break
        total, share = np.zeros((len(ring), 3), np.float32), np.zeros(len(ring), np.float32)
        for d, k in zip(steps_to, weight):
            q = ring + d
            m = np.flatnonzero(full[q])
            total[m] += px[flat(q[m]), :3] * k
            share[m] += k
        at = flat(ring)
        px[at, :3] = total / share[:, None]
        px[at, 3] = 1.0
        full[ring] = True
        last = ring


def write_tiff(path, px, w, h):
    """16-bit RGB without compression. The numbers go in as they are, like Non-Color in Blender. The file is
    complete or not there at all: it only gets its name when everything is written."""
    rows = 64
    first = np.arange(0, h, rows)
    size = (np.minimum(first + rows, h) - first) * w * 6
    short, long, ratio, text = 3, 4, 5, 2

    def table(offsets):
        head, more = [], b''
        start = 8 + 2 + 15 * 12 + 4
        for tag, kind, values in (
                (256, long, [w]), (257, long, [h]), (258, short, [16, 16, 16]), (259, short, [1]), (262, short, [2]),
                (273, long, offsets), (274, short, [1]), (277, short, [3]), (278, long, [rows]), (279, long, size),
                (282, ratio, [72, 1]), (283, ratio, [72, 1]), (284, short, [1]), (296, short, [2]),
                (305, text, SOFTWARE + b'\0')):
            if kind == text:
                data, n = values, len(values)
            else:
                data = np.asarray(values, '<u2' if kind == short else '<u4').tobytes()
                n = len(values) // 2 if kind == ratio else len(values)
            if len(data) > 4:
                data, more = struct.pack('<I', start + len(more)), more + data + b'\0' * (len(data) % 2)
            head.append(struct.pack('<HHI', tag, kind, n) + data.ljust(4, b'\0'))
        return b'II*\0' + struct.pack('<IH', 8, len(head)) + b''.join(head) + b'\0' * 4 + more
    base = len(table(size))
    offsets = base + np.r_[0, np.cumsum(size[:-1])]
    part = path + ".part"
    try:
        with open(part, 'wb') as f:
            f.write(table(offsets))
            for y in first.tolist():                    # the first row of the file is the top one
                a = px[max(h - y - rows, 0) * w:(h - y) * w, :3].reshape(-1, w, 3)[::-1]
                f.write((np.clip(a, 0.0, 1.0) * 65535.0 + 0.5).astype('<u2').tobytes())
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def is_ours(path):
    """Written by this add-on and not changed by another program since."""
    try:
        with open(path, 'rb') as f:
            return SOFTWARE in f.read(4096)
    except OSError:
        return False


# ------------------------------------------------------------------------------------------------
# the button

class SB_OT_bake(Operator):
    bl_idname = 'simple_bevel.bake'
    bl_label = "Bake Normals"
    bl_description = ("Bake the normals of the objects in Bevel Mode with Cycles: one 32-bit float image for each "
                      "material, with the name of the material. A copy of each is saved next to the .blend, as "
                      "16-bit TIFF without compression.\n"
                      "Normal space and margin are those of the Bake panel in the render properties")
    bl_options = {'REGISTER', 'UNDO'}

    replace: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'}, description="Replace files made by other programs")

    @classmethod
    def poll(cls, context):
        if not session.settings(context.scene).enabled:
            return False
        if session.busy():
            cls.poll_message_set("Wait until the bake or render is done")
            return False
        if not bpy.data.filepath:
            cls.poll_message_set("Save the .blend first, the baked files go next to it")
            return False
        return True

    def invoke(self, context, event):
        self.modal_wanted = not bpy.app.background and context.window is not None
        self.strange = self._strange(context)
        if self.strange and not self.replace:
            self.replace = True                         # that is what OK means
            return context.window_manager.invoke_props_dialog(self, width=340)
        return self.execute(context)

    def draw(self, context):
        col = self.layout.column(align=True)
        col.label(text="Replace?", icon='QUESTION')
        for name in self.strange[:6]:
            col.label(text=name)
        if len(self.strange) > 6:
            col.label(text="and %d more" % (len(self.strange) - 6))
        col.label(text="Already there, and not made by this bake" if len(self.strange) == 1 else
                  "They are already there, and not made by this bake")

    @staticmethod
    def _strange(context):
        folder = os.path.dirname(bpy.path.abspath(bpy.data.filepath))
        names = file_names(plan(context.scene)[0]).values()
        return [n for n in names if os.path.exists(os.path.join(folder, n)) and not is_ours(os.path.join(folder, n))]

    def execute(self, context):
        global note
        note = ("", 'NONE')
        sets, self.left = plan(context.scene)
        if not sets:
            self.report({'ERROR'}, "Nothing to bake" + (": %s, %s" % self.left[0] if self.left else ""))
            return {'CANCELLED'}
        strange = [] if self.replace else self._strange(context)
        if strange:
            self.report({'ERROR'}, "%s is already there and was not made by this bake" % strange[0])
            return {'CANCELLED'}
        try:
            self.job = Job(context, sets)
            if not getattr(self, 'modal_wanted', False):
                while self.job.next():
                    self.job.step(context)
                return self._result(context)
        except (RuntimeError, MemoryError) as err:
            return self._failed(err)
        self.timer = context.window_manager.event_timer_add(0.02, window=context.window)
        context.window_manager.modal_handler_add(self)
        self._say(context)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        """One step per tick. Nothing else gets through until it is done."""
        if event.type == 'ESC' and self.job.todo:
            self._quiet(context)
            self.job.clean(context)
            self.report({'WARNING'}, "Bake stopped, nothing was saved")
            session.redraw()
            return {'FINISHED'}
        if event.type != 'TIMER':
            return {'RUNNING_MODAL'}
        try:
            if self.job.next():
                self.job.step(context)
                self._say(context)
                return {'RUNNING_MODAL'}
        except Exception as err:                        # never leave the window locked behind
            if not isinstance(err, RuntimeError):
                traceback.print_exc()
            session.baking = False
            self._quiet(context)
            return self._failed(err)
        self._quiet(context)
        return self._result(context)

    def cancel(self, context):
        """Blender closes, or another file is opened."""
        if getattr(self, 'timer', None) is not None:    # else it was only the question that was cancelled
            self._quiet(context)
            self.job.clean(context)

    def _say(self, context):
        text = self.job.next()
        context.workspace.status_text_set(text + ("     Esc: stop" if self.job.todo else "") if text else None)
        session.redraw()

    def _quiet(self, context):
        context.window_manager.event_timer_remove(self.timer)
        self.timer = None
        context.workspace.status_text_set(None)

    def _failed(self, err):
        global note
        text = str(err).replace("Error: ", "").strip().split("\n")[0] or (
            "Not enough memory" if isinstance(err, MemoryError) else "Blender could not bake")
        note = (text, 'ERROR')
        self.report({'ERROR'}, text)
        session.redraw()
        return {'CANCELLED'}

    def _result(self, context):
        global note
        done, bad = self.job.saved, self.job.bad
        if done:
            text = "Saved " + (done[0] if len(done) == 1 else "%d files" % len(done))
            note = (text, 'CHECKMARK')
            self.report({'INFO'}, "%s next to the .blend" % text)
        for text in bad:
            note = (text, 'ERROR')
            self.report({'ERROR'}, text)
        if self.left and not bad:
            self.report({'WARNING'}, "Not baked: %s (%s)" % self.left[0] + (
                " and %d more" % (len(self.left) - 1) if self.left[1:] else ""))
        session.redraw()
        return {'FINISHED'}


CLASSES = (SB_OT_bake,)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
