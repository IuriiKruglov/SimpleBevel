# SPDX-License-Identifier: GPL-3.0-or-later
# Simple Bevel - (c) 2026 Iurii Kruglov & Claude
"""Coloured edges in the viewport: blue is the narrowest bevel, red the widest."""

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from . import core, session

STOPS = np.array([(0.05, 0.28, 1.0), (0.0, 0.75, 0.95), (0.15, 0.85, 0.25), (1.0, 0.82, 0.05), (1.0, 0.12, 0.06)])

_handles = []
_batches = {}
_built = -1
_range = None
_shader = None


def colours(t):
    x = np.clip(t, 0, 1) * (len(STOPS) - 1)
    i = np.minimum(x.astype(int), len(STOPS) - 2)
    return STOPS[i] + (STOPS[i + 1] - STOPS[i]) * (x - i)[:, None]


def _line_shader():
    global _shader
    if _shader is None:
        _shader = gpu.shader.from_builtin(('' if bpy.app.version >= (4, 0) else '3D_') + 'POLYLINE_SMOOTH_COLOR')
    return _shader


def width_range(st):
    """Narrowest and widest visible bevel, or None."""
    lo, hi = np.inf, -np.inf
    for _, r in session.shown:
        w = r.widths if st.show_crossings else r.widths[r.kinds != core.CROSS]
        if len(w):
            lo, hi = min(lo, float(w.min())), max(hi, float(w.max()))
    return (lo, hi) if hi >= lo else None


def _build(st):
    global _built, _range
    _batches.clear()
    _range = width_range(st)
    _built = (session.version, st.show_crossings)
    if _range is None:
        return
    lo, hi = _range
    sh = _line_shader()
    for name, r in session.shown:
        for kind, m in (('edge', r.kinds != core.CROSS), ('cross', r.kinds == core.CROSS)):
            if not m.any() or (kind == 'cross' and not st.show_crossings):
                continue
            w = r.widths[m]
            t = (w - lo) / (hi - lo) if hi - lo > 1e-7 else np.zeros(len(w))
            c = np.ones((len(w), 4), np.float32)
            c[:, :3] = colours(t)
            c[:, 3] = 1.0 if kind == 'edge' else 0.75
            pos = np.ascontiguousarray(r.lines[m], np.float32).reshape(-1, 3)
            _batches[name, kind] = batch_for_shader(sh, 'LINES', {'pos': pos, 'color': np.repeat(c, 2, 0)})


def _towards_viewer(rv3d):
    """Pull the lines a hair in front of the surface they lie on."""
    if rv3d.is_perspective:
        return Matrix.Scale(1.0 - 0.0008, 4)
    return Matrix.Translation((0, 0, rv3d.view_distance * 0.002))


def draw_lines():
    context = bpy.context
    st = session.settings(context.scene)
    space = context.space_data
    if not session.shown:
        _batches.clear()                                # switched off: hand the video memory back
        return
    if not (st.enabled and st.show_edges and space.overlay.show_overlays):
        return
    if _built != (session.version, st.show_crossings):
        _build(st)
    rv3d, region = context.region_data, context.region
    sh = _line_shader()
    gpu.state.blend_set('ALPHA')
    see_through = space.shading.show_xray and space.shading.type in {'SOLID', 'WIREFRAME'}
    gpu.state.depth_test_set('NONE' if see_through else 'LESS_EQUAL')
    gpu.state.depth_mask_set(False)
    sh.bind()
    sh.uniform_float('viewportSize', (region.width, region.height))
    pull = _towards_viewer(rv3d)
    scale = context.preferences.system.ui_scale
    with gpu.matrix.push_pop():
        for name, _ in session.shown:
            ob = context.scene.objects.get(name)
            if ob is None or not ob.visible_in_viewport_get(space):
                continue
            gpu.matrix.load_matrix(pull @ rv3d.view_matrix @ ob.matrix_world)
            for kind, width in (('cross', st.line_width * 0.6), ('edge', st.line_width)):
                b = _batches.get((name, kind))
                if b is not None:
                    sh.uniform_float('lineWidth', max(width * scale, 1.0))
                    b.draw(sh)
        # keep the selection readable on top of the colours
        for name, lines in session.selection(context)['lines'].items():
            pts = [p for line in lines for p in line]
            b = batch_for_shader(sh, 'LINES', {'pos': pts, 'color': [(1, 1, 1, 1)] * len(pts)})
            gpu.matrix.load_matrix(pull @ pull @ rv3d.view_matrix @ context.scene.objects[name].matrix_world)
            sh.uniform_float('lineWidth', max(st.line_width * 0.4, 1.0) * scale)
            b.draw(sh)
    gpu.state.depth_mask_set(False)
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('NONE')


UNITS = {'KILOMETERS': (1e-3, 'km'), 'METERS': (1, 'm'), 'CENTIMETERS': (100, 'cm'), 'MILLIMETERS': (1000, 'mm'),
         'MICROMETERS': (1e6, 'µm')}


def nice(value, scene=None):
    """Length the way the scene shows it."""
    u = (scene or bpy.context.scene).unit_settings
    if u.system == 'NONE':
        return '%.4g' % value
    value *= u.scale_length
    if u.length_unit in UNITS:
        k, name = UNITS[u.length_unit]
        return '%.4g %s' % (value * k, name)
    return bpy.utils.units.to_string(u.system, 'LENGTH', value, precision=3, split_unit=False)


def draw_legend():
    context = bpy.context
    st = session.settings(context.scene)
    if not (st.enabled and st.show_edges and session.shown and _range) or not context.space_data.overlay.show_overlays:
        return
    lo, hi = _range
    s = context.preferences.system.ui_scale
    w, h = 160 * s, 8 * s
    left = sum(r.width for r in context.area.regions if r.type == 'TOOLS' and r.alignment == 'LEFT') if \
        context.preferences.system.use_region_overlap else 0
    x, y = left + 16 * s, 16 * s
    sh = gpu.shader.from_builtin('SMOOTH_COLOR' if bpy.app.version >= (4, 0) else '3D_SMOOTH_COLOR')
    n = 24
    t = np.linspace(0, 1, n + 1) if hi - lo > 1e-7 else np.zeros(n + 1)
    c = np.c_[colours(t), np.ones(n + 1)]
    pos, col = [], []
    for k in range(n + 1):
        px = x + w * k / n
        pos += [(px, y, 0), (px, y + h, 0)]
        col += [tuple(c[k]), tuple(c[k])]
    batch_for_shader(sh, 'TRI_STRIP', {'pos': pos, 'color': col}).draw(sh)
    if bpy.app.version >= (4, 0):
        blf.size(0, 11 * s)
    else:
        blf.size(0, int(11 * s), 72)
    blf.color(0, 0.92, 0.92, 0.92, 1)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 3, 0, 0, 0, 0.8)
    a, b = nice(lo), nice(hi)
    blf.position(0, x, y + h + 5 * s, 0)
    blf.draw(0, a if hi - lo > 1e-7 else "Bevel " + a)
    if hi - lo > 1e-7:
        blf.position(0, x + w - blf.dimensions(0, b)[0], y + h + 5 * s, 0)
        blf.draw(0, b)
    blf.disable(0, blf.SHADOW)


def _guard(fn):
    def run():
        try:
            fn()
        except Exception:                               # a drawing error must not repeat on every redraw
            import traceback
            traceback.print_exc()
            unregister()
    return run


def register():
    if bpy.app.background or _handles:
        return
    add = bpy.types.SpaceView3D.draw_handler_add
    _handles.append(add(_guard(draw_lines), (), 'WINDOW', 'POST_VIEW'))
    _handles.append(add(_guard(draw_legend), (), 'WINDOW', 'POST_PIXEL'))


def unregister():
    global _shader, _built
    while _handles:
        bpy.types.SpaceView3D.draw_handler_remove(_handles.pop(), 'WINDOW')
    _batches.clear()
    _shader, _built = None, -1
