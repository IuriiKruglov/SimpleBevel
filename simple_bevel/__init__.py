# SPDX-License-Identifier: GPL-3.0-or-later
# Simple Bevel - (c) 2026 Iurii Kruglov & Claude
# https://github.com/IuriiKruglov/SimpleBevel

bl_info = {
    'name': "Simple Bevel",
    'author': "Iurii Kruglov, Claude",
    'version': (1, 3, 0),
    'blender': (3, 6, 0),
    'location': "3D View > Sidebar > Simple Bevel",
    'description': "Bevels by shader for normal map bakes: width per edge, flat edges, bevel groups, one-click bake",
    'doc_url': "https://github.com/IuriiKruglov/SimpleBevel",
    'tracker_url': "https://github.com/IuriiKruglov/SimpleBevel/issues",
    'category': "Material",
}

if 'core' in locals():                                  # updated or switched on again while Blender runs
    import importlib
    for _name in ('core', 'nodes', 'tables', 'store', 'session', 'props', 'ops', 'bake', 'overlay', 'ui'):
        importlib.reload(importlib.import_module('.' + _name, __package__))     # an update may bring new ones
from . import core, nodes, tables, store, session, props, ops, bake, overlay, ui      # noqa: E402,F401

PARTS = (props, ops, bake, session, overlay, ui)


def register():
    for m in PARTS:
        m.register()


def unregister():
    import bpy
    if any(s.simple_bevel.enabled for s in bpy.data.scenes):
        with ops.object_mode(bpy.context):
            session.disable(bpy.context)
    for m in reversed(PARTS):
        m.unregister()
