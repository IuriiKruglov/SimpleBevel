# SPDX-License-Identifier: GPL-3.0-or-later
# Simple Bevel - (c) 2026 Iurii Kruglov & Claude

import bpy
from bpy.types import Panel, UIList

from . import bake, session
from .overlay import nice


def count(n, what):
    return "%d %s%s" % (n, what, "" if n == 1 else "s")


def crossings(col, data, width):
    """Switch and width of the chamfers where parts meet, for the whole asset or for a group."""
    row = col.row(heading="Crossings", align=True)
    row.prop(data, 'crossings', text="")
    sub = row.row(align=True)
    sub.active = data.crossings
    sub.prop(data, width, text="")


class SB_UL_groups(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index):
        row = layout.row(align=True)
        here = item.uid in session.groups_here(context)
        row.prop(item, 'name', text="", emboss=False, icon='LAYER_ACTIVE' if here else 'LAYER_USED')
        sub = row.row(align=True)
        sub.alignment = 'RIGHT'
        sub.active = False
        sub.label(text=nice(item.width) if item.crossings else "off")


class Base:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Simple Bevel"


class SB_PT_main(Base, Panel):
    bl_idname = 'SB_PT_main'
    bl_label = "Simple Bevel"

    def draw(self, context):
        st = session.settings(context.scene)
        col = self.layout.column()
        row = col.row()
        row.scale_y = 1.5
        row.operator('simple_bevel.toggle', text="Bevel Mode", icon='CHECKBOX_HLT' if st.enabled else 'CHECKBOX_DEHLT',
                     depress=st.enabled)
        if session.problem:
            box = col.box()
            box.label(text="Could not update the bevel", icon='ERROR')
            box.label(text=session.problem[:80])
        if not st.enabled:
            return
        objects = session.listed(context.scene)
        if context.mode == 'OBJECT':
            row = col.row(align=True)
            row.operator('simple_bevel.objects', text=count(len(objects), "Object")).action = 'SELECT'
            row.operator('simple_bevel.objects', text="", icon='ADD').action = 'ADD'
            row.operator('simple_bevel.objects', text="", icon='REMOVE').action = 'REMOVE'
        odd = [(ob.name, names[0]) for ob in objects for names in [session.render_differs(ob)] if names]
        if odd:
            col.label(text="Bakes differently: %s (%s)" % odd[0] + (" +%d" % (len(odd) - 1) if odd[1:] else ""),
                      icon='ERROR')
        if context.scene.render.use_simplify \
                and getattr(getattr(context.scene, 'cycles', None), 'texture_limit', 'OFF') != 'OFF':
            col.label(text="Simplify > Texture Limit breaks the bevel", icon='ERROR')
        col = self.layout.column()
        col.use_property_split = True
        col.use_property_decorate = False
        col.prop(st, 'width')
        crossings(col, st, 'cross_width')
        col.prop(st, 'angle')
        col.prop(st, 'softness', slider=True)


class SubPanel(Base):
    bl_parent_id = 'SB_PT_main'

    @classmethod
    def poll(cls, context):
        return session.settings(context.scene).enabled


class SB_PT_edges(SubPanel, Panel):
    bl_label = "Selected Edges"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.mode == 'EDIT_MESH'

    def draw(self, context):
        layout = self.layout
        if not session.edited(context):
            layout.operator('simple_bevel.objects', text="Add Object", icon='ADD').action = 'ADD'
            return
        me = session.edited(context)[0].data
        s = session.selection(context)
        if not s['edges']:
            layout.label(text="Select edges")
            return
        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False
        col.prop(me.simple_bevel, 'width')
        sub = col.row()
        sub.enabled = s['open'] > 0
        sub.prop(me.simple_bevel, 'flat')
        row = layout.row(align=True)
        row.operator('simple_bevel.edge_reset')
        row.operator('simple_bevel.edge_none')
        if s['auto'] == s['edges']:
            text = "default width"
        elif s['high'] - s['low'] > 1e-6:
            text = "%s to %s" % (nice(s['low']), nice(s['high']))
        elif s['off'] == s['edges']:
            text = "no bevel"
        else:
            text = "own width"
        layout.label(text="%s, %s" % (count(s['edges'], "edge"), text))


class SB_PT_groups(SubPanel, Panel):
    bl_label = "Bevel Groups"

    def draw(self, context):
        layout = self.layout
        st = session.settings(context.scene)
        row = layout.row()
        row.template_list('SB_UL_groups', '', st, 'groups', st, 'active', rows=3)
        side = row.column(align=True)
        side.operator('simple_bevel.group', text="", icon='ADD').action = 'ADD'
        side.operator('simple_bevel.group', text="", icon='REMOVE').action = 'DELETE'
        if not 0 <= st.active < len(st.groups):
            return
        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False
        crossings(col, st.groups[st.active], 'width')
        col = layout.column(align=True)
        for pair in (('ASSIGN', 'REMOVE'), ('SELECT', 'DESELECT')):
            row = col.row(align=True)
            for action in pair:
                row.operator('simple_bevel.group', text=action.title()).action = action
        n = sum(st.groups[st.active].uid in e.members for e in session.cache.values())
        layout.label(text="In " + count(n, "object") if n else "Empty group")


class SB_PT_display(SubPanel, Panel):
    bl_label = "Show Bevels"

    def draw_header(self, context):
        self.layout.prop(session.settings(context.scene), 'show_edges', text="")

    def draw(self, context):
        st = session.settings(context.scene)
        col = self.layout.column()
        col.use_property_split = True
        col.use_property_decorate = False
        col.active = st.show_edges
        col.prop(st, 'show_crossings')
        col.prop(st, 'line_width')


class SB_PT_bake(SubPanel, Panel):
    bl_label = "Bake"

    def draw(self, context):
        layout = self.layout
        st = session.settings(context.scene)
        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False
        sub = col.column(align=True)
        sub.prop(st, 'bake_width')
        sub.prop(st, 'bake_height')
        col.prop(st, 'bake_samples')
        row = layout.row()
        row.scale_y = 1.3
        row.operator('simple_bevel.bake', text="Baking..." if session.baking else "Bake Normals", icon='RENDER_STILL')
        sets, left = bake.plan(context.scene)
        names = list(bake.file_names(sets).values())
        col = layout.column(align=True)
        for name in names[:4]:
            col.label(text=name, icon='IMAGE_DATA')
        if names[4:]:
            col.label(text="and %d more" % len(names[4:]), icon='BLANK1')
        if left:
            col.label(text="%s: %s" % left[0] + (" +%d" % (len(left) - 1) if left[1:] else ""), icon='ERROR')
        if not bpy.data.filepath:
            col.label(text="Save the .blend first", icon='INFO')
        elif bake.note[0] and not session.baking:
            col.label(text=bake.note[0], icon=bake.note[1])


CLASSES = (SB_UL_groups, SB_PT_main, SB_PT_edges, SB_PT_groups, SB_PT_display, SB_PT_bake)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
