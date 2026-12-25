# SPDX-License-Identifier: GPL-3.0-or-later
# Simple Bevel - (c) 2026 Iurii Kruglov & Claude
"""Keeps edge widths and bevel groups while the mode is off.

While the mode is on they are plain mesh attributes, so modelling tools carry them along. When it is
switched off they are packed into one string on the mesh datablock and the attributes are removed.
Coming back, an untouched mesh gets them by index, an edited one by position."""

import base64
import json
import zlib

import numpy as np

WIDTH, FLAT, GROUP = NAMES = ('sb_width', 'sb_flat', 'sb_group')
KINDS = ((WIDTH, 'FLOAT', 'EDGE', np.float32), (FLAT, 'INT', 'EDGE', np.int32), (GROUP, 'INT', 'FACE', np.int32))


# ------------------------------------------------------------------------------------------------
# attributes on the mesh (object mode)

def has_layers(me):
    return any(me.attributes.get(n) is not None for n in NAMES)


def ensure_layers(me):
    for name, kind, domain, _ in KINDS:
        a = me.attributes.get(name)
        if a is not None and (a.data_type != kind or a.domain != domain):
            me.attributes.remove(a)
            a = None
        if a is None:
            keep = me.attributes.active.name if me.attributes.active else None
            me.attributes.new(name, kind, domain)
            _activate(me, keep)


def drop_layers(me, was_active=''):
    keep = me.attributes.active.name if me.attributes.active else ''
    for name in NAMES:
        a = me.attributes.get(name)
        if a is not None:
            me.attributes.remove(a)
    _activate(me, was_active if keep in NAMES or not keep else keep)


def _activate(me, name):
    a = me.attributes.get(name) if name else None
    if a is not None and me.attributes.active is not a:
        me.attributes.active = a


def _get(me, name, n, dtype):
    out = np.zeros(n, dtype)
    a = me.attributes.get(name)
    if a is not None and len(a.data) == n and n:
        a.data.foreach_get('value', out)
    return out


def _set(me, name, values):
    if len(values):
        me.attributes[name].data.foreach_set('value', values)


# ------------------------------------------------------------------------------------------------
# packing

def _pack(data):
    out = {k: [str(v.dtype), v.shape, base64.b85encode(zlib.compress(np.ascontiguousarray(v).tobytes(), 6)).decode()]
           for k, v in data.items()}
    return json.dumps(dict(version=1, data=out), separators=(',', ':'))


def _unpack(text):
    try:
        raw = json.loads(text)
        if raw.get('version') != 1:
            return None
        return {k: np.frombuffer(zlib.decompress(base64.b85decode(b)), t).reshape(s)
                for k, (t, s, b) in raw['data'].items()}
    except (ValueError, KeyError, TypeError, zlib.error):
        return None


def _shape(me):
    nv, ne, nl, nf = len(me.vertices), len(me.edges), len(me.loops), len(me.polygons)
    co = np.empty(nv * 3, np.float32)
    ev = np.empty(ne * 2, np.int32)
    lv = np.empty(nl, np.int32)
    ls = np.empty(nf, np.int32)
    for coll, name, a in ((me.vertices, 'co', co), (me.edges, 'vertices', ev), (me.loops, 'vertex_index', lv),
                          (me.polygons, 'loop_start', ls)):
        if len(a):
            coll.foreach_get(name, a)
    crc = zlib.crc32(ls.tobytes(), zlib.crc32(lv.tobytes(), zlib.crc32(ev.tobytes())))
    return co.reshape(-1, 3), ev.reshape(-1, 2), lv, ls, np.array([nv, ne, nl, nf, crc], np.int64)


def _faces(me, co):
    nf = len(me.polygons)
    c, n = np.empty(nf * 3, np.float32), np.empty(nf * 3, np.float32)
    if nf:
        me.polygons.foreach_get('center', c)
        me.polygons.foreach_get('normal', n)
    return c.reshape(-1, 3), n.reshape(-1, 3)


def save(me, known=None):
    """Attributes -> string. Returns '' when there is nothing worth keeping. known: groups that still exist."""
    co, ev, _, _, sig = _shape(me)
    w = _get(me, WIDTH, len(ev), np.float32)
    f = _get(me, FLAT, len(ev), np.int32)
    g = _get(me, GROUP, len(me.polygons), np.int32)
    if known is not None:
        g[~np.isin(g, list(known))] = 0
    e, p = np.flatnonzero((w != 0) | (f != 0)), np.flatnonzero(g)
    if not len(e) and not len(p):
        return ''
    c, n = _faces(me, co)
    return _pack(dict(sig=sig, edge=e.astype(np.int32), width=w[e], flat=f[e].astype(np.int8), at=co[ev[e]],
                      face=p.astype(np.int32), group=g[p], center=c[p], normal=n[p]))


def group_ids(me):
    """Numbers of the bevel groups this mesh has faces in, no matter whether the mode is on (object mode)."""
    if has_layers(me):
        g = _get(me, GROUP, len(me.polygons), np.int32)
    else:
        d = _unpack(me.simple_bevel.saved) if me.simple_bevel.saved else None
        g = d['group'] if d is not None else np.zeros(0, np.int32)
    return set(np.unique(g[g != 0]).tolist())


def fill_group(me, uid, instead_of=None):
    """Put every face into a group (object mode), or only the ones of another group."""
    g = _get(me, GROUP, len(me.polygons), np.int32)
    g[slice(None) if instead_of is None else g == instead_of] = uid
    _set(me, GROUP, g)
    me.update_tag()


def load(me, text):
    """String -> attributes. Returns the number of saved edges and faces that found no home."""
    ensure_layers(me)
    d = _unpack(text) if text else None
    if d is None:
        return 0
    co, ev, lv, ls, sig = _shape(me)
    w, f = np.zeros(len(ev), np.float32), np.zeros(len(ev), np.int32)
    g = np.zeros(len(me.polygons), np.int32)
    lost = 0
    if np.array_equal(sig, d['sig']):
        w[d['edge']], f[d['edge']] = d['width'], d['flat']
        g[d['face']] = d['group']
    else:
        lost = _match_edges(co, ev, d, w, f) + _match_faces(me, co, ev, lv, ls, d, g)
    _set(me, WIDTH, w)
    _set(me, FLAT, f)
    _set(me, GROUP, g)
    return lost


def _match_edges(co, ev, d, w, f):
    """Old edges that still exist, were cut into pieces or became part of a longer one."""
    if not len(ev) or not len(d['edge']):
        return len(d['edge'])
    A, B = co[ev[:, 0]].astype(np.float64), co[ev[:, 1]].astype(np.float64)
    a, b = d['at'][:, 0].astype(np.float64), d['at'][:, 1].astype(np.float64)
    tol = max(float(np.linalg.norm(np.ptp(co, axis=0))) * 1e-5, 1e-6)
    left = 0
    len2 = ((B - A) ** 2).sum(1)
    for k in range(len(a)):
        e = b[k] - a[k]
        ee = max(float(e @ e), 1e-20)

        def off(p, o, u, uu):
            t = np.clip(((p - o) @ u) / uu, 0, 1)
            return np.linalg.norm(p - o - t[:, None] * u, axis=1)
        inside = (off(A, a[k], e, ee) < tol) & (off(B, a[k], e, ee) < tol) & (len2 > tol * tol)
        if not inside.any():
            # the old edge may now be a part of a longer one
            U = B - A
            ta = np.clip(((a[k] - A) * U).sum(1) / np.maximum(len2, 1e-20), 0, 1)
            tb = np.clip(((b[k] - A) * U).sum(1) / np.maximum(len2, 1e-20), 0, 1)
            inside = ((np.linalg.norm(A + U * ta[:, None] - a[k], axis=1) < tol)
                      & (np.linalg.norm(A + U * tb[:, None] - b[k], axis=1) < tol) & (ee * 4 > len2))
        if inside.any():
            w[inside], f[inside] = d['width'][k], d['flat'][k]
        else:
            left += 1
    return left


def _match_faces(me, co, ev, lv, ls, d, g):
    n = len(g)
    if not n or not len(d['face']):
        return len(d['face'])
    c, m = _faces(me, co)
    tol = max(float(np.linalg.norm(np.ptp(co, axis=0))) * 1e-5, 1e-6)
    from mathutils.kdtree import KDTree
    tree = KDTree(n)
    for i, p in enumerate(c.tolist()):
        tree.insert(p, i)
    tree.balance()
    left = 0
    for p, q, group in zip(d['center'].tolist(), d['normal'], d['group'].tolist()):
        hit = [i for _, i, _ in tree.find_range(p, tol) if float(m[i] @ q) > 0.9]
        for i in hit:
            g[i] = group
        left += not hit
    # groups normally cover whole parts: new faces join the group of the part they grew on
    part = np.arange(len(co))
    a, b = ev[:, 0], ev[:, 1]
    while True:
        x, y = part[a], part[b]
        diff = x != y
        if not diff.any():
            break
        part[np.maximum(x[diff], y[diff])] = np.minimum(x[diff], y[diff])
        while True:
            nxt = part[part]
            if np.array_equal(nxt, part):
                break
            part = nxt
    shell = part[lv[ls]]
    for s in np.unique(shell[g != 0]):
        own = shell == s
        vals, cnt = np.unique(g[own & (g != 0)], return_counts=True)
        if len(vals) == 1 and cnt[0] * 2 > own.sum():
            g[own] = vals[0]
    return left
