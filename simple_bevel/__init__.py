# SPDX-License-Identifier: GPL-3.0-or-later
# Simple Bevel - (c) 2026 Iurii Kruglov & Claude
# https://github.com/IuriiKruglov/SimpleBevel

bl_info = {
    'name': "Simple Bevel",
    'author': "Iurii Kruglov, Claude",
    'version': (1, 2, 0),
    'blender': (3, 6, 0),
    'location': "3D View > Sidebar > Simple Bevel",
    'description': "Bevel shader for normal map bakes: width per edge, flat edges, crossing meshes, bevel groups",
    'doc_url': "https://github.com/IuriiKruglov/SimpleBevel",
    'tracker_url': "https://github.com/IuriiKruglov/SimpleBevel/issues",
    'category': "Material",
}

if 'core' in locals():
    import importlib
    for _m in (core, nodes, tables, store, session, props, ops, overlay, ui):       # noqa: F821
        importlib.reload(_m)
else:
    from . import core, nodes, tables, store, session, props, ops, overlay, ui

PARTS = (props, ops, session, overlay, ui)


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
