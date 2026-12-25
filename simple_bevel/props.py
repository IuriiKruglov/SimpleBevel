# SPDX-License-Identifier: GPL-3.0-or-later
# Simple Bevel - (c) 2026 Iurii Kruglov & Claude
"""Settings. Everything here is saved in the .blend and stays there when the mode is off."""

import math

import bpy
from bpy.props import (BoolProperty, CollectionProperty, FloatProperty, IntProperty, PointerProperty,
                       StringProperty)
from bpy.types import PropertyGroup

from . import session


def _touch(self, context):
    if session.settings(context.scene).enabled:
        session.touch([])                               # the meshes are the same, only the numbers changed


def _soft(self, context):
    session.set_softness(self.softness)


def _redraw(self, context):
    session.redraw()


WIDTH = dict(subtype='DISTANCE', unit='LENGTH', min=0.0, soft_max=0.5, step=0.1, precision=4)


class SB_Object(PropertyGroup):
    object: PointerProperty(type=bpy.types.Object)


class SB_Group(PropertyGroup):
    """Members are marked with uid on their faces, in whichever mesh they are."""
    uid: IntProperty()
    crossings: BoolProperty(name="Chamfer Inside Group", default=True, update=_touch,
                            description="Chamfer the lines where parts of this group cross or touch each other, "
                                        "also when they are different objects")
    width: FloatProperty(name="Width", default=0.02, update=_touch,
                         description="Chamfer width where parts of this group meet. The edges next to such a "
                                     "line can set another one", **WIDTH)


class SB_Mesh(PropertyGroup):
    """Lives on the mesh: undo in edit mode only covers properties of the edited datablock."""

    def _get_width(self):
        return session.selection()['mean']

    def _set_width(self, value):
        def change(e, w, f):
            e[w] = value if value > 0.0 else -1.0
        session.paint_edges(bpy.context, change)

    def _get_flat(self):
        s = session.selection()
        return s['open'] > 0 and s['flat'] == s['open']

    def _set_flat(self, value):
        def change(e, w, f):
            if e.is_boundary:
                e[f] = 1 if value else 0
        session.paint_edges(bpy.context, change)

    width: FloatProperty(name="Width", get=_get_width, set=_set_width, options={'SKIP_SAVE'},
                         description="Bevel width of the selected edges, measured on each side of the edge. Edges "
                                     "that end inside another part set the width of the chamfer where the two "
                                     "parts meet. Zero means no bevel", **WIDTH)
    flat: BoolProperty(name="Flat Edge", get=_get_flat, set=_set_flat, options={'SKIP_SAVE'},
                       description="Round the selected open edges of surfaces that have no thickness. Where such an "
                                   "edge lies on another part, the chamfer between the two counts instead")
    saved: StringProperty(description="Edge widths, flat edges and group members while Bevel Mode is off")
    stand_in: StringProperty()
    was_active: StringProperty()


class SB_Scene(PropertyGroup):
    enabled: BoolProperty(name="Bevel Mode")
    objects: CollectionProperty(type=SB_Object, description="Objects that take part, now or when it was last on")
    groups: CollectionProperty(type=SB_Group)
    active: IntProperty(name="Active Group")
    bin: CollectionProperty(type=SB_Group, description="Deleted groups that undo may still bring back")
    width: FloatProperty(name="Width", default=0.02, update=_touch,
                         description="Bevel width of every sharp edge that has no width of its own", **WIDTH)
    angle: FloatProperty(name="Min Angle", default=math.radians(5), min=0.0, max=math.pi, subtype='ANGLE',
                         update=_touch, description="Sharp edges flatter than this get no bevel by default. "
                                                    "Smooth shaded edges never do")
    softness: FloatProperty(name="Softness", default=0.5, min=0.0, max=1.0, subtype='FACTOR', update=_soft,
                            description="0 is a round arc, 1 fades in slowly like the Cycles Bevel node")
    crossings: BoolProperty(name="Crossing Meshes", default=True, update=_touch,
                            description="Chamfer the lines where parts of one object cross or touch each other. "
                                        "Bevel groups are left out, they have a switch and a width of their own")
    cross_width: FloatProperty(name="Crossing Width", default=0.02, update=_touch,
                               description="Chamfer width where parts of one object meet. The edges next to such "
                                           "a line can set another one", **WIDTH)
    bake_width: IntProperty(name="Width", default=4096, min=16, max=16384, subtype='PIXEL',
                            description="Width of the baked images")
    bake_height: IntProperty(name="Height", default=4096, min=16, max=16384, subtype='PIXEL',
                             description="Height of the baked images")
    bake_samples: IntProperty(name="Samples", default=16, min=1, soft_max=256, max=4096,
                              description="Samples per texel, only for this bake. The bevel has no noise, 16 are "
                                          "enough for a 4096 map. Small maps gain from more")
    show_edges: BoolProperty(name="Show Bevels", default=True, update=_redraw,
                             description="Colour bevelled edges in the viewport: blue is the narrowest, red the widest")
    show_crossings: BoolProperty(name="Crossing Lines", default=True, update=_redraw,
                                 description="Also show the lines where meshes cross")
    line_width: FloatProperty(name="Line", default=3.0, min=1.0, max=10.0, update=_redraw,
                              description="Thickness of the highlighted edges in pixels")


CLASSES = (SB_Object, SB_Group, SB_Mesh, SB_Scene)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.simple_bevel = PointerProperty(type=SB_Scene)
    bpy.types.Mesh.simple_bevel = PointerProperty(type=SB_Mesh)


def unregister():
    del bpy.types.Mesh.simple_bevel
    del bpy.types.Scene.simple_bevel
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
