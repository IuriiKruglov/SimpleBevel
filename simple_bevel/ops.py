# SPDX-License-Identifier: GPL-3.0-or-later
# Simple Bevel - (c) 2026 Iurii Kruglov & Claude

import random
from contextlib import contextmanager

import bmesh
import bpy
from bpy.props import EnumProperty
from bpy.types import Operator

from . import session, store


@contextmanager
def object_mode(context):
    """Attributes and modifiers can only be added cleanly outside of edit mode."""
    ob = context.view_layer.objects.active
    mode = ob.mode if ob is not None else 'OBJECT'
    if mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    try:
        yield
    finally:
        if mode != 'OBJECT':
            bpy.ops.object.mode_set(mode=mode)


class SB_OT_toggle(Operator):
    bl_idname = 'simple_bevel.toggle'
    bl_label = "Bevel Mode"
    bl_description = ("On: adds a temporary bevel to the selected objects and to everything that shares a bevel "
                      "group with them. With nothing selected it takes the objects from last time.\n"
                      "Off: puts every material, modifier and mesh back and keeps your widths and groups in the file")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        if session.baking:
            cls.poll_message_set("Wait until the bake is done")
            return False
        if not session.settings(context.scene).enabled and not session.settings(context.scene).objects \
                and not any(o.type == 'MESH' for o in context.selected_objects) and context.mode != 'EDIT_MESH':
            cls.poll_message_set("Select one or more mesh objects first")
            return False
        return True

    def execute(self, context):
        st = session.settings(context.scene)
        edited = list(context.objects_in_mode) if context.mode == 'EDIT_MESH' else []
        with object_mode(context):
            if st.enabled:
                session.disable(context)
                self.report({'INFO'}, "Bevel Mode off, everything is back as it was")
                return {'FINISHED'}
            lost, skipped = session.enable(context, edited)
        if skipped:
            self.report({'WARNING'}, "%d linked objects can't be bevelled" % skipped)
        elif lost:
            self.report({'WARNING'}, "The mesh changed: %d saved edges or faces were not found again" % lost)
        return {'FINISHED'}


def chosen(context):
    """Selected mesh objects, in edit mode the ones being edited."""
    if context.mode == 'EDIT_MESH':
        return [o for o in context.objects_in_mode if session.usable(o, context.scene)]
    return [o for o in context.selected_objects if session.usable(o, context.scene)]


class SB_OT_objects(Operator):
    bl_idname = 'simple_bevel.objects'
    bl_label = "Bevel Mode Objects"
    bl_options = {'REGISTER', 'UNDO'}

    action: EnumProperty(options={'HIDDEN'}, items=tuple((k, k.title(), '') for k in ('ADD', 'REMOVE', 'SELECT')))

    @classmethod
    def description(cls, context, props):
        return {'ADD': "Bevel the selected objects as well",
                'REMOVE': "Take the selected objects out of Bevel Mode and restore them. "
                          "Their bevel settings stay in the file",
                'SELECT': "Select all objects that are in Bevel Mode"}[props.action]

    @classmethod
    def poll(cls, context):
        return session.settings(context.scene).enabled and not session.baking

    def execute(self, context):
        scene = context.scene
        if self.action == 'SELECT':
            for ob in session.listed(scene):
                if ob.visible_get():
                    ob.select_set(True)
            return {'FINISHED'}
        add = self.action == 'ADD'
        picked = [o for o in chosen(context) if session.is_listed(o, scene) != add]
        if not picked:
            self.report({'INFO'}, "Select objects that are not in Bevel Mode yet" if add else
                        "Select objects that are in Bevel Mode")
            return {'CANCELLED'}
        with object_mode(context):
            if add:
                session.add_objects(session.companions(picked, scene), scene)
            else:
                for ob in picked:
                    session.detach(ob, scene)
            session.refresh(context)
        return {'FINISHED'}


class EdgeOperator:
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return session.settings(context.scene).enabled and not session.baking and bool(session.edited(context))


class SB_OT_edge_reset(EdgeOperator, Operator):
    bl_idname = 'simple_bevel.edge_reset'
    bl_label = "Default"
    bl_description = "Selected edges follow the default width again"

    def execute(self, context):
        def change(e, w, f):
            e[w] = 0.0
        session.paint_edges(context, change)
        return {'FINISHED'}


class SB_OT_edge_none(EdgeOperator, Operator):
    bl_idname = 'simple_bevel.edge_none'
    bl_label = "No Bevel"
    bl_description = ("Keep the selected edges sharp. Edges that end inside another part take away the chamfer "
                      "where the two parts meet")

    def execute(self, context):
        def change(e, w, f):
            e[w] = -1.0
        session.paint_edges(context, change)
        return {'FINISHED'}


class SB_OT_group(Operator):
    bl_idname = 'simple_bevel.group'
    bl_label = "Bevel Group"
    bl_options = {'REGISTER', 'UNDO'}

    action: EnumProperty(options={'HIDDEN'}, items=tuple(
        (k, k.title(), '') for k in ('ADD', 'DELETE', 'ASSIGN', 'REMOVE', 'SELECT', 'DESELECT')))

    @classmethod
    def description(cls, context, props):
        edit = context.mode == 'EDIT_MESH'
        what = "faces" if edit else "objects"
        return {'ADD': "New bevel group. Its bevels look as if the rest of the asset was not there, also where the "
                       "rest covers or touches it. Only parts of the same group are chamfered where they meet, "
                       "even if they are different objects",
                'DELETE': "Delete this group, its faces are in no group then",
                'ASSIGN': "Put the selected %s into this group%s" % (
                    what, ". A selected edge stands for the faces beside it" if edit else ""),
                'REMOVE': "Take the selected %s out of this group" % what,
                'SELECT': "Select the %s of this group" % what,
                'DESELECT': "Deselect the %s of this group" % what}[props.action]

    @classmethod
    def poll(cls, context):
        return (session.settings(context.scene).enabled and not session.baking
                and context.mode in {'OBJECT', 'EDIT_MESH'})

    def execute(self, context):
        scene, st = context.scene, session.settings(context.scene)
        edit = context.mode == 'EDIT_MESH'
        if self.action == 'ADD':
            names, n = {g.name for g in st.groups}, 1
            while "Group %d" % n in names:
                n += 1
            group = st.groups.add()
            group.uid = random.randrange(1, 2 ** 31 - 1)    # one of a kind, also when files are merged
            group.name = "Group %d" % n
            group.width = st.cross_width
            st.active = len(st.groups) - 1
            return {'FINISHED'}
        if not 0 <= st.active < len(st.groups):
            return {'CANCELLED'}
        group = st.groups[st.active]
        if self.action in {'SELECT', 'DESELECT'}:
            self._select(context, group.uid, self.action == 'SELECT', edit)
            return {'FINISHED'}
        if self.action == 'DELETE':
            for ob in session.listed(scene):
                if ob.mode == 'EDIT':
                    self._paint(ob.data, lambda bm, g: [f for f in bm.faces if f[g] == group.uid], 0)
                elif not edit:
                    store.fill_group(ob.data, 0, group.uid)
            session.bury(scene, st.active)
            return {'FINISHED'}
        if not self._assign(context, group.uid, self.action == 'ASSIGN', edit):
            self.report({'WARNING'}, "Select something first (L picks a whole part)" if edit else
                        "Select mesh objects first")
            return {'CANCELLED'}
        return {'FINISHED'}

    def _assign(self, context, uid, put, edit):
        """Returns how many faces or objects were picked."""
        scene = context.scene
        picked = chosen(context)
        new = [o for o in picked if put and not session.is_listed(o, scene)]
        if new:                                         # whatever joins a group takes part
            with object_mode(context):
                session.add_objects(new, scene)
        n = 0
        meshes = list(dict.fromkeys(o.data for o in picked if session.is_listed(o, scene)))
        for me in meshes:
            if edit:
                n += self._paint(me, lambda bm, g: [f for f in session.picked_faces(bm) if put or f[g] == uid],
                                 uid if put else 0)
            else:
                store.fill_group(me, uid if put else 0, None if put else uid)
                n += 1
        session.forget_selection()
        session.touch([o.name for o in session.listed(scene) if o.data in meshes])
        return n

    @staticmethod
    def _paint(me, pick, uid):
        session.edit_layers(me)
        bm = bmesh.from_edit_mesh(me)
        layer = bm.faces.layers.int[store.GROUP]
        faces = pick(bm, layer)
        for f in faces:
            f[layer] = uid
        bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
        return len(faces)

    @staticmethod
    def _select(context, uid, on, edit):
        if not edit:
            for ob in session.listed(context.scene):
                if uid in store.group_ids(ob.data) and ob.visible_get():
                    ob.select_set(on)
            return
        for ob in session.edited(context):
            bm = bmesh.from_edit_mesh(ob.data)
            layer = bm.faces.layers.int.get(store.GROUP)
            for f in bm.faces:
                if layer is not None and f[layer] == uid and not f.hide:
                    f.select_set(on)
            bm.select_flush_mode()
            bmesh.update_edit_mesh(ob.data, loop_triangles=False, destructive=False)


CLASSES = (SB_OT_toggle, SB_OT_objects, SB_OT_edge_reset, SB_OT_edge_none, SB_OT_group)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
