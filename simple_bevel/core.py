# SPDX-License-Identifier: GPL-3.0-or-later
# Simple Bevel - (c) 2026 Iurii Kruglov & Claude
"""Geometry side of the bevel: turns an evaluated mesh into the tables the shader reads.

The stock Cycles Bevel node averages every surface it finds inside a sphere, including the ones
behind the shaded face. Here the bevel is built from the edges themselves:

  segment  one side of a bevelled edge, of a flat (open) edge or of a line where two meshes cross.
           It stores where it runs, how wide the band is and which normal lies on the other side.
  entry    "this segment may shade this face". Entries only spread over the connected surface the
           segment lies on, so nothing behind or underneath a face can ever reach it.
  cell     the shader looks at a fixed number of entries, so busy faces are split into a small grid
           and every cell keeps its own short list.

All lengths are world units: `S` removes the object's rotation but keeps its scale. Objects that share a
bevel group are joined into one surface first, solved together and taken apart again at the end.

Every bevel group is a world of its own (see set_clubs): its parts cut, cover and touch each other, but
whatever belongs to another world is treated as if it wasn't there.
"""

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

SLOTS = 16                  # entries evaluated per shading point
MAX_CELLS = 64              # per side of the grid on one face
BLEND = 10.0                # how firmly the closest one of several pieces with the same far side wins
COS_SOFT = np.cos(np.radians(0.6))      # corner normals closer than this are "smooth shaded"
COS_FLOW = np.cos(np.radians(35.0))     # a band may flow over hard edges flatter than this
ALONE = -(1 << 40)                      # club of faces that neither cross nor cover anything
TINY = 1e-9                             # edges shorter than this have no direction
CLOSE = 0.6                             # parts closer than this share of the largest gap count as touching
TIP = np.radians(40.0)                  # a side with a smaller angle in a corner is a tip
HARD = 0.35                             # that gap at the edges of closed parts, compared with open borders


# ------------------------------------------------------------------------------------------------
# small vector helpers

def _dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def _norm(v):
    n = np.sqrt(_dot(v, v))
    return v / np.maximum(n, 1e-30)[:, None]


def _read(coll, name, count, dtype, width=1):
    a = np.empty(count * width, dtype)
    if count:
        coll.foreach_get(name, a)
    return a.reshape(-1, width) if width > 1 else a


def _expand(count):
    """For counts [2, 0, 3] return (owner, k) = ([0,0,2,2,2], [0,1,0,1,2])."""
    owner = np.repeat(np.arange(len(count)), count)
    first = np.repeat(np.cumsum(count) - count, count)
    return owner, np.arange(len(owner)) - first


def _groups(key):
    """Sort by key, return (order, start, size) of the runs."""
    order = np.argsort(key, kind='stable')
    k = key[order]
    start = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]) if len(k) else np.zeros(0, np.int64)
    return order, start, np.diff(np.r_[start, len(k)])


def _components(n, a, b):
    """Label connected components of n items linked by pairs (a, b)."""
    p = np.arange(n)
    while len(a):
        pa, pb = p[a], p[b]
        m = pa != pb
        if not m.any():
            break
        a, b, pa, pb = a[m], b[m], pa[m], pb[m]
        p[np.maximum(pa, pb)] = np.minimum(pa, pb)
        while True:
            q = p[p]
            if np.array_equal(q, p):
                break
            p = q
    return p


def _closest_param(p, a, e):
    ee = _dot(e, e)
    return np.clip(_dot(p - a, e) / np.maximum(ee, 1e-30), 0.0, 1.0)


def _seg_seg(p1, d1, p2, d2):
    """Distance between segments p1 + s*d1 and p2 + t*d2."""
    r = p1 - p2
    a = np.maximum(_dot(d1, d1), 1e-30)
    e = np.maximum(_dot(d2, d2), 1e-30)
    b, c, f = _dot(d1, d2), _dot(d1, r), _dot(d2, r)
    den = a * e - b * b
    s = np.where(den > 1e-12 * a * e, np.clip((b * f - c * e) / np.maximum(den, 1e-30), 0, 1), 0.0)
    t = (b * s + f) / e
    s = np.where(t < 0, np.clip(-c / a, 0, 1), np.where(t > 1, np.clip((b - c) / a, 0, 1), s))
    t = np.clip(t, 0, 1)
    q = r + d1 * s[:, None] - d2 * t[:, None]
    return np.sqrt(_dot(q, q))


# ------------------------------------------------------------------------------------------------
# reading the mesh

class Surface:
    """Plain arrays of an evaluated mesh, in rotation-free world scale."""

    def __init__(self, me, matrix, names):
        matrix = np.array(matrix, dtype=np.float64)
        m3 = matrix[:3, :3]
        val, vec = np.linalg.eigh(m3.T @ m3)
        val = np.sqrt(np.maximum(val, 1e-20))
        val = np.maximum(val, val.max() * 1e-5)         # squashed flat, still has to be turned back
        if val.max() - val.min() < 1e-4 * val.max():
            self.S = np.eye(3) * val.mean()
        else:
            self.S = vec @ np.diag(val) @ vec.T
        # turning an object changes the last digits, that must not look like another scale
        self.S = np.round(self.S, 6 - int(np.ceil(np.log10(val.max())))) + 0.0
        self.Si = np.linalg.inv(self.S)
        self.R, self.T = m3 @ self.Si, matrix[:3, 3]    # from here to the world
        self.part = None                                # only joined surfaces consist of several objects
        self.club = np.zeros(len(me.polygons), np.int64)

        nv, ne, nl, nf = len(me.vertices), len(me.edges), len(me.loops), len(me.polygons)
        self.nv, self.ne, self.nl, self.nf = nv, ne, nl, nf
        self.co = _read(me.vertices, 'co', nv, np.float32, 3).astype(np.float64) @ self.S
        self.lv = _read(me.loops, 'vertex_index', nl, np.int32)
        self.le = _read(me.loops, 'edge_index', nl, np.int32)
        self.ls = _read(me.polygons, 'loop_start', nf, np.int32)
        self.lt = _read(me.polygons, 'loop_total', nf, np.int32)
        self.fn = _norm(_read(me.polygons, 'normal', nf, np.float32, 3).astype(np.float64) @ self.Si)
        self.lf = np.repeat(np.arange(nf), self.lt)
        k = np.arange(nl) - self.ls[self.lf] if nl else np.zeros(0, np.int64)
        self.nx = self.ls[self.lf] + (k + 1) % self.lt[self.lf] if nl else k

        if hasattr(me, 'calc_normals_split'):           # up to 4.0
            me.calc_normals_split()
            cn = _read(me.loops, 'normal', nl, np.float32, 3)
        else:
            cn = _read(me.corner_normals, 'vector', nl, np.float32, 3)
        self.cn = _norm(cn.astype(np.float64) @ self.Si)

        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        self.tl = _read(me.loop_triangles, 'loops', nt, np.int32, 3)
        self.tf = _read(me.loop_triangles, 'polygon_index', nt, np.int32)

        w, f, g = names
        self.width = self._attribute(me, w, 'EDGE', ne, np.float32)
        self.flat = self._attribute(me, f, 'EDGE', ne, np.int32) != 0
        self.group = self._attribute(me, g, 'FACE', nf, np.int32)

    @classmethod
    def join(cls, parts):
        """Several objects as one, in the space of the first."""
        s = cls.__new__(cls)
        s.S = s.Si = np.eye(3)
        s.nv, s.ne, s.nl, s.nf = (sum(getattr(q, n) for q in parts) for n in ('nv', 'ne', 'nl', 'nf'))
        base, s.frames = parts[0], []
        out = {n: [] for n in ('co', 'lv', 'le', 'ls', 'lt', 'fn', 'cn', 'tl', 'tf')}
        v0 = e0 = l0 = f0 = 0
        for q in parts:
            R, t = base.R.T @ q.R, base.R.T @ (q.T - base.T)
            lv, le, cn, tl = q.lv, q.le, q.cn, q.tl
            if np.linalg.det(R) < 0:                    # mirrored against the first one: turn the faces around
                n, k = q.lt[q.lf], np.arange(q.nl) - q.ls[q.lf]
                turn = q.ls[q.lf] + (n - k) % n
                lv, le, cn, tl = lv[turn], le[q.ls[q.lf] + n - 1 - k], cn[turn], turn[tl][:, ::-1]
            for name, a in (('co', q.co @ R.T + t), ('lv', lv + v0), ('le', le + e0), ('ls', q.ls + l0), ('lt', q.lt),
                            ('fn', q.fn @ R.T), ('cn', cn @ R.T), ('tl', tl + l0), ('tf', q.tf + f0)):
                out[name].append(a)
            s.frames.append((R, t, q.S, q.Si, f0, f0 + q.nf))
            v0, e0, l0, f0 = v0 + q.nv, e0 + q.ne, l0 + q.nl, f0 + q.nf
        for name, a in out.items():
            setattr(s, name, np.concatenate(a))
        s.lf = np.repeat(np.arange(s.nf), s.lt)
        k = np.arange(s.nl) - s.ls[s.lf]
        s.nx = s.ls[s.lf] + (k + 1) % s.lt[s.lf]
        s.part = np.repeat(np.arange(len(parts)), [q.nf for q in parts])
        s.club = -1 - s.part
        for name in ('width', 'flat', 'group'):
            setattr(s, name, np.concatenate([getattr(q, name) for q in parts]))
        return s

    def set_clubs(self, width_of):
        """Faces only cross, cover and touch faces of their own club: that is their bevel group, or their
        object if they are in no group. Without a crossing width (width_of(groups) is 0) they are alone."""
        club = np.where(self.group > 0, self.group.astype(np.int64), -1 - (0 if self.part is None else self.part))
        self.club = np.where(width_of(self.group) > 0, club, ALONE)

    @staticmethod
    def _attribute(me, name, domain, n, dtype):
        a = me.attributes.get(name)
        if a is None or a.domain != domain or len(a.data) != n:
            return np.zeros(n, dtype)
        return _read(a.data, 'value', n, dtype)

    def digests(self):
        """Cheap fingerprints: (shape, bevel settings painted on the mesh)."""
        from zlib import crc32

        def run(c, *arrays):
            for a in arrays:
                c = crc32(np.ascontiguousarray(a).tobytes(), c)
            return c
        shape = run(0, np.array([self.nv, self.ne, self.nl, self.nf]), self.S, self.co.astype(np.float32),
                    self.lv, self.lt, self.cn.astype(np.float32))
        return shape, run(0, self.width, self.flat, self.group)


# ------------------------------------------------------------------------------------------------
# segments

class Segments:
    """Struct of arrays; every row is one side of a bevelled line, face `nf` on its left."""

    # a, b      ends                     na, nb  normal of the other side there    oa, ob  own normal there
    # ka, kb    strength at the ends     w       width                             va, vb  names of the corners
    # ga, gb    how far the band begins behind the line there, where parts float a hair above each other
    # vc, vd    second names, where a line ends on two edges at once
    # near, far faces on both sides      patch   which surface lies on the other side
    FIELDS = ('a', 'b', 'na', 'nb', 'oa', 'ob', 'ka', 'kb', 'ga', 'gb', 'w', 'near', 'far', 'patch',
              'va', 'vb', 'vc', 'vd', 'kind')

    def __init__(self, **kw):
        for f in self.FIELDS:
            setattr(self, f, kw[f])

    def __len__(self):
        return len(self.w)

    @classmethod
    def join(cls, parts):
        return cls(**{f: np.concatenate([getattr(p, f) for p in parts]) for f in cls.FIELDS})


EDGE, FLAT, CROSS, TOUCH, FILL = 0, 1, 2, 3, 4


def _edge_pairs(s):
    """Ordered pairs of corners (i, j) that run along the same edge on two different faces.

    Open edges lying exactly on top of each other (unwelded meshes) count as one edge."""
    uses = np.bincount(s.le, minlength=s.ne)
    ve = s.le.astype(np.int64)
    weld = np.arange(s.nv)
    bl = np.flatnonzero(uses[s.le] == 1)
    matched = np.zeros(s.nl, bool)
    if len(bl):
        bv = np.unique(np.r_[s.lv[bl], s.lv[s.nx[bl]]])
        p = s.co[bv]
        q = np.round((p - p.min(0)) / 1e-5).astype(np.int64)
        key = (q[:, 0] * 73856093) ^ (q[:, 1] * 19349663) ^ (q[:, 2] * 83492791)
        owner = np.zeros(s.nv, np.int64)                # borders of different groups stay apart
        home = s.group.astype(np.int64) + (0 if s.part is None else s.part << 32)
        owner[s.lv] = np.unique(home, return_inverse=True)[1].ravel()[s.lf]
        _, first, inv = np.unique(np.c_[key, owner[bv]], axis=0, return_index=True, return_inverse=True)
        weld[bv] = bv[first][inv.ravel()]
        if s.part is not None:
            weld = _weld_objects(s, bl, weld)
        a, b = weld[s.lv[bl]], weld[s.lv[s.nx[bl]]]
        key = np.minimum(a, b) * s.nv + np.maximum(a, b)
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        hit = (cnt[inv] > 1) & (a != b)
        ve[bl[hit]] = s.ne + inv[hit]
        matched[bl[hit]] = True

    order, start, size = _groups(ve)
    size = np.where(size > 6, 0, size)                  # hopelessly non-manifold: leave alone
    item, _ = _expand(size)
    row = start[item] + _expand(size)[1]
    owner, k = _expand(size[item])
    i = order[row[owner]]
    j = order[start[item[owner]] + k]
    m = i != j
    open_loops = bl[~matched[bl]]
    return i[m], j[m], ve, weld, open_loops, _shared_borders(s, open_loops)


def _shared_borders(s, loops):
    """Open borders of different groups that lie on each other. They would be one edge without the groups, so
    each side gets an edge of its own, as if the part was closed there. In an inner corner only parts in a group
    do, the rest passes behind them. Returns how sharp the common edge would be for every corner (cosine),
    2 = nothing to round."""
    out = np.full(s.nl, 2.0)
    if not len(loops) or (s.group == s.group[0]).all():
        return out
    v = np.r_[s.lv[loops], s.lv[s.nx[loops]]]
    q = np.round((s.co[v] - s.co[v].min(0)) / 1e-5).astype(np.int64)
    if s.part is not None:
        q = np.c_[q, np.tile(s.part[s.lf[loops]], 2)]
    spot = np.unique(q, axis=0, return_inverse=True)[1].ravel()
    a, b = spot[:len(loops)], spot[len(loops):]
    order, start, size = _groups(np.minimum(a, b) * len(spot) + np.maximum(a, b))
    size = np.where(size > 6, 0, size)
    item, k = _expand(size)
    row = start[item] + k
    own, k = _expand(size[item])
    i, j = order[row[own]], order[start[item[own]] + k]
    m = (s.group[s.lf[loops[i]]] != s.group[s.lf[loops[j]]]) & (a[i] != b[i])
    i, j = i[m], j[m]
    same = (a[i] == a[j])[:, None]
    i, j = loops[i], loops[j]
    shade = np.minimum(_dot(s.cn[i], np.where(same, s.cn[j], s.cn[s.nx[j]])),
                       _dot(s.cn[s.nx[i]], np.where(same, s.cn[s.nx[j]], s.cn[j])))
    n = s.fn[s.lf[i]]
    outward = np.cross(s.co[s.lv[s.nx[i]]] - s.co[s.lv[i]], n)
    m = (shade < COS_SOFT) & ((s.group[s.lf[i]] != 0) | (_dot(outward, s.fn[s.lf[j]]) > 0))
    return _group_min(out, i[m], np.minimum(shade, _dot(n, s.fn[s.lf[j]]))[m])


def _weld_objects(s, loops, weld):
    """Open borders of different objects that lie on each other become one, if they are in the same group."""
    owner = np.zeros(s.nv, np.int64)
    owner[s.lv] = s.part[s.lf]
    club = np.tile(s.club[s.lf[loops]], 2)
    v = np.r_[s.lv[loops], s.lv[s.nx[loops]]]
    key = np.unique(club[club >= 0] * s.nv + v[club >= 0])
    club, v = key // s.nv, key % s.nv
    tol = max(float(np.linalg.norm(np.ptp(s.co, axis=0))) * 1e-5, 2e-5)
    pairs = []
    for c in np.unique(club):
        k = v[club == c]
        if owner[k].min() == owner[k].max():
            continue
        tree = KDTree(len(k))
        for n, p in enumerate(s.co[k].tolist()):
            tree.insert(p, n)
        tree.balance()
        for n, p in enumerate(s.co[k].tolist()):
            pairs += [(k[n], k[m]) for _, m, _ in tree.find_range(p, tol) if m > n and owner[k[n]] != owner[k[m]]]
    if not pairs:
        return weld
    a, b = np.array(pairs, np.int64).T
    k = np.flatnonzero(weld != np.arange(s.nv))
    return _components(s.nv, np.r_[k, a], np.r_[weld[k], b])


def _far_normals(s, weld, i, j):
    same = weld[s.lv[j]] == weld[s.lv[i]]
    a = np.where(same[:, None], s.cn[j], s.cn[s.nx[j]])
    b = np.where(same[:, None], s.cn[s.nx[j]], s.cn[j])
    return a, b


def _pick_width(explicit, automatic, default):
    """0 = automatic, > 0 = set by hand, < 0 = bevel switched off."""
    return np.where(explicit > 0, explicit, np.where((explicit == 0) & automatic, default, 0.0))


def _carry_on(flat, edge, home):
    """A rounded border that carries on as an edge has the side of that edge behind it, unless it turns a real
    corner there."""
    ends, name = np.r_[edge.va, edge.vb], np.r_[flat.va, flat.vb]
    order = np.argsort(ends, kind='stable')
    lo, hi = (np.searchsorted(ends[order], name, side) for side in ('left', 'right'))
    i, k = _expand(hi - lo)
    e, n = order[lo[i] + k], len(flat)
    turn = _dot(np.concatenate([flat.na, flat.nb])[i], np.concatenate([edge.na, edge.nb])[e])
    i, e = i % n, e % len(edge)
    m = np.flatnonzero((home[flat.near[i]] == home[edge.near[e]]) & (turn > np.cos(np.radians(45))))
    m = m[np.argsort(turn[m], kind='stable')]           # the straightest one is written last
    _, chain = np.unique(flat.patch, return_inverse=True)
    side = np.full(int(chain.max()) + 1, -1)
    side[chain.ravel()[i[m]]] = edge.patch[e[m]]
    flat.patch = np.where(side[chain.ravel()] >= 0, side[chain.ravel()], flat.patch)


def _flat_segments(s, topo, flat, default, first_patch):
    """Open borders as if the surface had a side there. Where they are sunk into other parts there is nothing to
    see, and where they rest on something the line between the two counts instead."""
    loops, weld = topo.open, topo.weld
    w = _pick_width(s.width[s.le[loops]].astype(np.float64), True, default) * flat
    e = s.co[s.lv[s.nx[loops]]] - s.co[s.lv[loops]]
    m = (w > 0) & (_dot(e, e) > TINY ** 2)
    row = np.where(m, np.cumsum(m) - 1, -1)
    loops, w = loops[m], w[m]
    if not len(loops):
        return None
    va, vb = s.lv[loops], s.lv[s.nx[loops]]
    a, b = s.co[va], s.co[vb]
    out = -_norm(np.cross(s.fn[s.lf[loops]], b - a))
    na, nb = out.copy(), out.copy()
    # neighbours along a smooth outline share one rounded side, real corners stay corners
    ends = np.r_[weld[va], weld[vb]]
    who = np.r_[np.arange(len(loops)), np.arange(len(loops))]
    order, start, size = _groups(ends)
    two = start[size == 2]
    p, q = order[two], order[two + 1]
    ok = _dot(out[who[p]], out[who[q]]) > np.cos(np.radians(45))
    p, q = p[ok], q[ok]
    mean = _norm(out[who[p]] + out[who[q]])
    both = np.concatenate([na, nb])
    both[p], both[q] = mean, mean
    na, nb = both[:len(loops)], both[len(loops):]
    chain = _components(len(loops), who[p], who[q])
    k, t0, t1, v0, v1, k0, k1 = topo.borders(s)
    k = row[k]
    m = (k >= 0) & (np.sqrt(_dot(b - a, b - a))[k] * (t1 - t0) > TINY)
    if not m.any():
        return None
    k, t0, t1, v0, v1, k0, k1 = (c[m] for c in (k, t0, t1, v0, v1, k0, k1))
    a, e, na, dn, n = a[k], (b - a)[k], na[k], (nb - na)[k], len(k)
    t0, t1, own = t0[:, None], t1[:, None], s.fn[s.lf[loops[k]]]
    return Segments(a=a + e * t0, b=a + e * t1, na=_norm(na + dn * t0), nb=_norm(na + dn * t1), oa=own, ob=own,
                    ka=k0, kb=k1, ga=np.zeros(n), gb=np.zeros(n), w=w[k], near=s.lf[loops[k]], far=np.full(n, -1),
                    patch=first_patch + chain[k], va=v0, vb=v1, vc=np.full(n, -1), vd=np.full(n, -1),
                    kind=np.full(n, FLAT))


# ------------------------------------------------------------------------------------------------
# where meshes cross

def _cut(T, corners, n, o):
    """The two points where triangles T pass through the planes (n, o), with the corners of the cut sides."""
    d = np.einsum('ijk,ik->ij', T - o[:, None], n)
    side = d >= 0
    cnt = side.sum(1)
    lone = np.where((cnt == 1)[:, None], side, ~side)
    k = np.argmax(lone, 1)
    r = np.arange(len(T))
    out = []
    for step in (1, 2):
        m = (k + step) % 3
        dk, dm = d[r, k], d[r, m]
        den = dk - dm
        t = dk / np.where(np.abs(den) < 1e-30, 1e-30, den)
        out.append((T[r, k] + (T[r, m] - T[r, k]) * t[:, None], corners[r, k], corners[r, m]))
    return (cnt == 1) | (cnt == 2), out


def _tri_lines(A, B, ca, cb, tol_a, tol_b):
    """Common line of triangle pairs: (row, start, end, corners at start, corners at end, nA, nB, real).

    The corners name the mesh edges a line ends on: one, or two where it ends on both triangles at once.
    A real crossing comes out in front on both sides, A by more than tol_a and B by more than tol_b. Where
    a face only ends at the back of another one, like in boxes that line up flush, there is nothing to see."""
    nA = _norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]))
    nB = _norm(np.cross(B[:, 1] - B[:, 0], B[:, 2] - B[:, 0]))
    axis = np.cross(nA, nB)
    ahead_a = np.einsum('ijk,ik->ij', A - B[:, :1], nB).max(1)
    ahead_b = np.einsum('ijk,ik->ij', B - A[:, :1], nA).max(1)
    row = np.flatnonzero(_dot(axis, axis) > np.sin(np.radians(4.0)) ** 2)   # nearly coplanar: no usable line
    real = (ahead_a > tol_a) & (ahead_b > tol_b)
    A, B, ca, cb, nA, nB, axis, real = (x[row] for x in (A, B, ca, cb, nA, nB, axis, real))
    axis = _norm(axis)
    g1, pa = _cut(A, ca, nB, B[:, 0])
    g2, pb = _cut(B, cb, nA, A[:, 0])
    cand = pa + pb
    u = np.stack([_dot(c[0], axis) for c in cand], 1)
    a1, b1 = (u[:, 0] > u[:, 1]).astype(int), (u[:, 2] > u[:, 3]).astype(int)
    r = np.arange(len(row))
    lo = np.where(np.minimum(u[:, 0], u[:, 1]) >= np.minimum(u[:, 2], u[:, 3]), a1, 2 + b1)
    hi = np.where(np.maximum(u[:, 0], u[:, 1]) <= np.maximum(u[:, 2], u[:, 3]), 1 - a1, 3 - b1)
    P = np.stack([c[0] for c in cand], 1)
    C = np.stack([np.stack([c[1], c[2]], 1) for c in cand], 1)
    ok = np.flatnonzero(g1 & g2 & (u[r, hi] - u[r, lo] > 1e-6))

    def ends(k, on_a, on_b):
        other = np.where(k < 2, on_b, on_a)
        tie = np.abs(u[r, k] - u[r, other]) < np.minimum(tol_b, 1e-3)
        return np.concatenate([C[r, k], np.where(tie[:, None], C[r, other], -1)], 1)[ok]
    ca, cb = ends(lo, a1, 2 + b1), ends(hi, 1 - a1, 3 - b1)
    lo, hi = lo[ok], hi[ok]
    return row[ok], P[ok, lo], P[ok, hi], ca, cb, nA[ok], nB[ok], real[ok]


class _World:
    """The triangles of one club with a search tree."""

    def __init__(self, s, tris):
        v, at = np.unique(s.lv[s.tl[tris]], return_inverse=True)
        self.tris = tris
        self.face = s.tf[tris].tolist()
        co, at = s.co[v].tolist(), at.reshape(-1, 3)
        self.tree = BVHTree.FromPolygons(co, at.tolist(), all_triangles=True)
        # overlap() loses pairs where the second corner of a triangle lies exactly in the plane of the other
        # one, which is common where parts share a corner. It finds them when the corners come in another order
        self.turned = BVHTree.FromPolygons(co, np.roll(at, 1, 1).tolist(), all_triangles=True)


def _stack(found):
    """Tables of lines, one below the other."""
    found = [x for x in found if x is not None]
    return {n: np.concatenate([x[n] for x in found]) for n in found[0]} if found else None


def _crossings(s, world, tol):
    """Lines where faces of one world pass through each other."""
    a, b, n = world.tree, world.turned, len(world.tris)
    pairs = a.overlap(a) + a.overlap(b) + b.overlap(b)
    if not pairs:
        return None
    p = np.sort(np.array(pairs, dtype=np.int64), 1)
    p = np.unique(p[:, 0] * n + p[:, 1])
    ta, tb = world.tris[p // n], world.tris[p % n]
    tv = s.lv[s.tl]
    m = (s.tf[ta] != s.tf[tb]) & (sum((tv[ta][:, k:k + 1] == tv[tb]).any(1).astype(int) for k in range(3)) < 2)
    ta, tb = ta[m], tb[m]                               # neighbours that share an edge don't cross
    row, a, b, ca, cb, nA, nB, real = _tri_lines(s.co[tv[ta]], s.co[tv[tb]], s.tl[ta], s.tl[tb], tol, tol)
    if not len(row):
        return None
    ta, tb, n = ta[row], tb[row], len(row)
    return dict(p=a, q=b, fa=s.tf[ta], fb=s.tf[tb], nA=nA, nB=nB, pl=ca, ql=cb,
                nap=_bary_normal(s, ta, a), naq=_bary_normal(s, ta, b),
                nbp=_bary_normal(s, tb, a), nbq=_bary_normal(s, tb, b), kind=np.full(n, CROSS), real=real,
                kp=np.ones(n), kq=np.ones(n), gp=np.zeros(n), gq=np.zeros(n), sp=np.zeros(n),
                sq=np.zeros(n), side=np.full(n, -1),
                **{name: np.full(n, -1) for name in ('pv', 'qv', 'pw', 'qw')})


def _contacts(s, world, weld, loops, opened, gap, tol):
    """Parts that only touch, or float a hair above each other, count as crossing too.

    Every sharp or open side is prolonged by its `gap`; where that strip meets the front of another
    surface there is a contact line. It has its full strength up to CLOSE times the gap and fades out from there.
    Returns the lines and how much of which side they replace: (side, from, to, strength at from, at to)."""
    none = None, (np.zeros(0, np.int64),) + (np.zeros(0),) * 4
    if not len(loops):
        return none
    f = s.lf[loops]
    va, vb = s.lv[loops], s.lv[s.nx[loops]]
    a, b = s.co[va], s.co[vb]
    out = -_norm(np.cross(s.fn[f], b - a))
    n = len(loops)
    back, ahead = out * (gap * 0.02)[:, None], out * gap[:, None]       # start a touch inside, exact contact is common
    up = s.fn[f] * (gap * 1e-3)[:, None]                # a border right on an edge meets the side that can be seen
    pts = np.concatenate([a - back, b - back, b + ahead, a + ahead]) + np.tile(up, (4, 1))
    k = np.arange(n)
    # facing the same way as the face they belong to
    tris = np.concatenate([np.stack([k, k + 2 * n, k + n], 1), np.stack([k, k + 3 * n, k + 2 * n], 1)])
    strips = BVHTree.FromPolygons(pts.tolist(), tris.tolist(), all_triangles=True)
    pairs = strips.overlap(world.tree)
    if not pairs:
        return none
    p = np.array(pairs, dtype=np.int64)
    st, tb = p[:, 0], world.tris[p[:, 1]]
    own = st % n
    tv = s.lv[s.tl]
    w = weld[tv[tb]]
    fb = s.tf[tb]
    nb = s.fn[fb]
    met = (w == weld[va[own]][:, None]).any(1) * 1 + (w == weld[vb[own]][:, None]).any(1)
    ok = (met <= opened[own]) & (f[own] != fb)          # an open border may part from a face it shares a corner with
    slope = _dot(out[own], nb)                          # coming from the front side only
    ok &= (slope < -0.25) | ((slope < -0.07) & opened[own] & (_dot(s.fn[f[own]], nb) > 0))
    st, tb, own, fb = st[ok], tb[ok], own[ok], fb[ok]
    if not len(st):
        return none
    zero = np.zeros((len(st), 3), np.int64)
    row, p0, p1, _, _, _, _, real = _tri_lines(pts[tris[st]], s.co[tv[tb]], zero, s.tl[tb], gap[own] * 1e-3, tol)
    if not real.any():
        return none
    row, p0, p1 = row[real], p0[real], p1[real]
    own, tb, fb = own[row], tb[row], fb[row]
    e = b[own] - a[own]
    t0, t1 = _closest_param(p0, a[own], e), _closest_param(p1, a[own], e)

    def along(t):
        return _norm(s.cn[loops[own]] * (1 - t)[:, None] + s.cn[s.nx[loops[own]]] * t[:, None])

    def corner(t):
        return np.where(t < 1e-3, weld[va[own]], np.where(t > 1 - 1e-3, weld[vb[own]], -1))

    def far_off(p, t):                                  # 0 = touching, 1 = as far as we care
        q = p - a[own] - e * t[:, None]
        return np.clip(np.sqrt(_dot(q, q)) / gap[own], 0, 1)
    # a side that rises steeply doesn't rest on anything, least of all one with an edge of its own
    g0, g1, d = far_off(p0, t0), far_off(p1, t1), p1 - p0
    rise = np.abs(g1 - g0) * gap[own] / np.sqrt(np.maximum(_dot(d, d), 1e-30))
    level = np.clip(np.where(opened[own], (0.36 - rise) / 0.2, (0.16 - rise) / 0.08), 0, 1)
    # cut where the strength begins to change
    u = (CLOSE - g0) / np.where(np.abs(g1 - g0) < 1e-9, 1e-9, g1 - g0)
    k = np.flatnonzero((u > 1e-3) & (u < 1 - 1e-3))
    i = np.r_[np.arange(len(g0)), k]
    lo, hi = np.zeros(len(i)), np.ones(len(i))
    hi[k], lo[len(g0):] = u[k], u[k]
    g0, g1 = g0[i] + (g1 - g0)[i] * lo, g0[i] + (g1 - g0)[i] * hi
    k0, k1 = (level[i] * np.clip((1 - g) / (1 - CLOSE), 0, 1) for g in (g0, g1))
    m = np.maximum(k0, k1) > 0.05
    i, lo, hi, g0, g1, k0, k1 = (x[m] for x in (i, lo, hi, g0, g1, k0, k1))
    p0, p1 = p0[i] + d[i] * lo[:, None], p0[i] + d[i] * hi[:, None]
    t0, t1 = t0[i] + (t1 - t0)[i] * lo, t0[i] + (t1 - t0)[i] * hi
    own, tb, fb, turn = own[i], tb[i], fb[i], t0 > t1
    rest = (loops[own], np.minimum(t0, t1), np.maximum(t0, t1), np.where(turn, k1, k0), np.where(turn, k0, k1))
    none_ = np.full((len(own), 4), -1)
    # how far the border is from the line, and how far behind it the other surface can be seen through the gap:
    # the flatter the part lies on it the more, nothing if it stands upright or leans over the front
    g0, g1 = g0 * gap[own], g1 * gap[own]
    lean = np.maximum(_dot(s.fn[f[own]], s.fn[fb]), 0.0)
    lean *= 1.0 + 1.5 * lean ** 2
    return dict(p=p0, q=p1, fa=f[own], fb=fb, nA=s.fn[f[own]], nB=s.fn[fb], pl=none_, ql=none_.copy(),
                nap=along(t0), naq=along(t1), nbp=_bary_normal(s, tb, p0), nbq=_bary_normal(s, tb, p1),
                kind=np.full(len(own), TOUCH), real=np.ones(len(own), bool), kp=k0, kq=k1, gp=g0, gq=g1,
                sp=g0 * lean, sq=g1 * lean, side=loops[own], pv=corner(t0), qv=corner(t1),
                pw=none_[:, 0], qw=none_[:, 0]), rest


def _beside(cross, touch, nf):
    """Contacts without the parts where the same two faces really cross."""
    if cross is None or touch is None:
        return touch
    key = [np.minimum(x['fa'], x['fb']) * nf + np.maximum(x['fa'], x['fb']) for x in (cross, touch)]
    order = np.argsort(key[0], kind='stable')
    lo, hi = (np.searchsorted(key[0][order], key[1], side) for side in ('left', 'right'))
    own, k = _expand(hi - lo)
    c = order[lo[own] + k]
    e = touch['q'] - touch['p']
    size = np.maximum(_dot(e, e), 1e-30)
    t = np.sort([_dot(cross[x][c] - touch['p'][own], e[own]) / size[own] for x in ('p', 'q')], 0)
    t0, t1 = np.zeros(len(e)), np.ones(len(e))
    m = (t[0] < 0.02) & (t[1] > 0)
    np.maximum.at(t0, own[m], t[1][m])
    m = (t[1] > 0.98) & (t[0] < 1) & (t[0] >= 0.02)
    np.minimum.at(t1, own[m], t[0][m])
    keep = t1 - t0 > 0.02
    if not keep.any():
        return None
    return _between({n: v[keep] for n, v in touch.items()}, t0[keep], t1[keep])


def _between(x, t0, t1):
    """The stretch from t0 to t1 of every line in a table."""
    out = dict(x)
    for p, q in (('p', 'q'), ('nap', 'naq'), ('nbp', 'nbq'), ('kp', 'kq'), ('gp', 'gq'), ('sp', 'sq')):
        u, d = x[p], x[q] - x[p]
        out[p], out[q] = (u + d * (t[:, None] if d.ndim > 1 else t) for t in (t0, t1))
        if p[0] == 'n':
            out[p], out[q] = _norm(out[p]), _norm(out[q])
    for t, end, names in ((t0, 0.0, ('pv', 'pw')), (t1, 1.0, ('qv', 'qw'))):
        for n in names:
            out[n] = np.where(t == end, x[n], -1)
    return out


def _bary_normal(s, tri, p):
    v = s.co[s.lv[s.tl[tri]]]
    e0, e1, e2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], p - v[:, 0]
    d00, d01, d11, d20, d21 = _dot(e0, e0), _dot(e0, e1), _dot(e1, e1), _dot(e2, e0), _dot(e2, e1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    y = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
    z = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
    n = s.cn[s.tl[tri]]
    return _norm(n[:, 0] * (1 - y - z)[:, None] + n[:, 1] * y[:, None] + n[:, 2] * z[:, None])


def _seam_widths(s, topo, width_of, patch):
    """Width of every line where parts cross or touch.

    An edge that is buried in the other part can't show a width of its own, so it sets the one of the line
    above it. The nearest edge decides, the smaller part is asked first. Where a part only touches the other
    one, the edge it touches with decides."""
    x = topo.cross
    fa, fb, side = x['fa'], x['fb'], x['side']
    w = width_of(s.group[fa])
    own = topo.own_width(s)
    if not own.any():
        return w
    # edges that take part: everything that is an edge to the eye, on surfaces where something was set
    edge = own != 0
    edge[topo.i[topo.hard]] = edge[topo.open] = True
    hot = np.zeros(s.nf, bool)
    hot[patch[s.lf[own != 0]]] = True
    edge = np.flatnonzero(edge & hot[patch[s.lf]])
    size = topo.parts(s)[1]
    n = len(w)
    row = np.tile(np.arange(n), 2)
    near, front = np.r_[fa, fb], np.concatenate([x['nB'], x['nA']])
    mid, along = (x['p'] + x['q']) * 0.5, _norm(x['q'] - x['p'])
    small = np.r_[size[fa] <= size[fb], np.where(side < 0, size[fb] <= size[fa], size[fb] < size[fa])]
    ask = np.r_[side < 0, np.ones(n, bool)] & hot[patch[near]]      # a touching side is known already
    left = np.ones(n, bool)

    def settle(m, loops):
        m = np.flatnonzero(m & left[row])
        if not len(m) or not len(loops):
            return
        pick, dist = _edge_below(s, topo, own, patch, mid[row[m]], along[row[m]], near[m], front[m], loops)
        order = np.argsort(-dist, kind='stable')        # the closer one of two sides is written last
        order = order[(pick[order] >= 0) & (own[pick[order]] != 0)]
        w[row[m[order]]] = np.maximum(own[pick[order]], 0.0)
        left[row[m[order]]] = False

    settle(ask & small, edge)
    k = np.flatnonzero(left & (side >= 0))
    k = k[own[side[k]] != 0]
    w[k], left[k] = np.maximum(own[side[k]], 0.0), False
    # of the bigger part only those that lie completely inside the smaller one
    edge = edge[(own[edge] != 0) & ~topo.pierced[topo.ve[edge]]]
    settle(ask & ~small, edge[topo.buried(s, edge)])
    return _bridge(x, w, left, topo.step * 4.0)


def _bridge(x, w, left, tol):
    """A bit of line that got no width goes with the lines it is attached to, if it is shorter than its chamfer."""
    if left.all() or not left.any():
        return w
    n = len(w)
    ends = np.concatenate([x['p'], x['q']])
    spot = []
    for k in (0.0, 0.5):                                # two grids, so that no pair is split by a cell border
        c = np.floor((ends - ends.min(0)) / tol + k).astype(np.int64)
        m = int(c.max()) + 1
        spot.append(np.unique((c[:, 0] * m + c[:, 1]) * m + c[:, 2], return_inverse=True)[1].ravel())
    size = int(spot[0].max()) + 1
    label = _components(size + int(spot[1].max()) + 1, spot[0], spot[1] + size)[spot[0]]
    size, row = int(label.max()) + 1, np.tile(np.arange(n), 2)
    open_ = left[row]
    label = _components(size + n, label[open_], row[open_] + size)[np.r_[label, np.arange(n) + size]]
    ends, line = label[:2 * n], label[2 * n:]
    e = x['q'] - x['p']
    total = np.bincount(line[left], weights=np.sqrt(_dot(e, e))[left], minlength=size + n)
    best = np.full(size + n, -1.0)
    np.maximum.at(best, ends[~open_], w[row[~open_]])
    m = left & (total[line] < w) & (best[line] >= 0)
    w[m] = best[line[m]]
    return w


def _edge_below(s, topo, own, patch, mid, along, near, front, loops):
    """The edge that lies closest to every line on the buried side. mid is a point on the line, along its
    direction, near the face it runs on and front the way out of the other part. Returns (loop or -1, distance)."""
    order, start, size = _groups(patch[s.lf[loops]])
    first, count = np.zeros(s.nf, np.int64), np.zeros(s.nf, np.int64)
    label = patch[s.lf[loops[order[start]]]]
    first[label], count[label] = start, size
    loops = loops[order]
    a, e = s.co[s.lv[loops]], s.co[s.lv[s.nx[loops]]] - s.co[s.lv[loops]]
    ee = np.maximum(_dot(e, e), 1e-30)
    pierced = topo.pierced[topo.ve[loops]]
    rank = np.where(own[loops] != 0, 1.0, 1.02)
    todo, total = patch[near], np.cumsum(count[patch[near]])
    pick, score = np.full(len(near), -1), np.full(len(near), np.inf)
    lo = 0
    while lo < len(near):                               # in portions
        hi = max(int(np.searchsorted(total, (total[lo - 1] if lo else 0) + 1000000)), lo + 1)
        r, k = _expand(count[todo[lo:hi]])
        r += lo
        k += first[todo[r]]
        lo = hi
        v = a[k] - mid[r]
        da = _dot(v, front[r]) - topo.step              # lying right on the surface is deep enough
        db = da + _dot(e[k], front[r])
        m = np.flatnonzero(np.minimum(da, db) < 0)
        r, k, v, da, db = r[m], k[m], v[m], da[m], db[m]
        cut = np.clip(da / np.where(np.abs(da - db) < 1e-30, 1e-30, da - db), 0, 1)
        t = np.clip(-_dot(v, e[k]) / ee[k], np.where(da < 0, 0, cut), np.where(db < 0, 1, cut))
        v += e[k] * t[:, None]
        cos = np.abs(_dot(e[k], along[r])) / np.sqrt(ee[k])
        # edges that come out of the other part count when they run along the line, not when they cross it
        m = np.flatnonzero((cos > 0.64) | ~(pierced[k] | (np.maximum(da, db) > 0)))
        r, k, v, cos = r[m], k[m], v[m], cos[m]
        d = np.sqrt(_dot(v, v)) * (3.0 - 2.0 * cos) * rank[k]
        m = np.lexsort((d, r))
        r, k, v, d = r[m], k[m], v[m], d[m]
        nth = np.arange(len(r)) - np.maximum.accumulate(np.where(np.r_[True, r[1:] != r[:-1]], np.arange(len(r)), 0)) \
            if len(r) else r
        for q in np.flatnonzero(nth < 4).tolist():
            i = r[q]
            if pick[i] < 0 and _stays_inside(s, topo, patch, mid[i], v[q], near[i]):
                pick[i], score[i] = loops[k[q]], d[q]
    return pick, score


def _stays_inside(s, topo, patch, p, v, face):
    """Can you go from p along v, close to the surface of face, without leaving the part it is stuck in?"""
    world = topo.worlds.get(int(s.club[face]))
    size = float(np.sqrt(v @ v))
    if world is None or size < topo.step:
        return True
    d = v / size
    o = p + v * 1e-3 + s.fn[face] * topo.step
    far, depth, skip = size * 0.998, 0, max(topo.step * 0.1, size * 1e-5)
    for _ in range(50):
        n, tri, dist = world.tree.ray_cast(o, d, far)[1:]
        if n is None:
            return True
        if patch[world.face[tri]] != patch[face]:
            depth += 1 if n[0] * d[0] + n[1] * d[1] + n[2] * d[2] < 0 else -1
            if depth < 0:
                return False
        o, far = o + d * (dist + skip), far - dist - skip
        if far <= 0:
            return True
    return True


def _cross_segments(s, x, w, patch):
    keep = w > 0
    if not keep.any():
        return None
    x = {k: v[keep] for k, v in x.items()}
    w = w[keep]
    p, q = x['p'], x['q']
    parts = []
    for near, far, np_, nq_ in (('a', 'b', x['nbp'], x['nbq']), ('b', 'a', x['nap'], x['naq'])):
        nn, nf = x['n' + near.upper()], x['n' + far.upper()]
        flip = _dot(np.cross(nn, q - p), nf) < 0                # keep the front of the other mesh left
        f = flip[:, None]

        def swap(u, v):
            return np.where(f if u.ndim > 1 else flip, v, u), np.where(f if u.ndim > 1 else flip, u, v)
        a, b = swap(p, q)
        na, nb = swap(np_, nq_)
        va, vb = swap(x['pv'], x['qv'])
        vc, vd = swap(x['pw'], x['qw'])
        oa, ob = swap(x['n' + near + 'p'], x['n' + near + 'q'])
        ka, kb = swap(x['kp'], x['kq'])
        # the line lies on b: there the band begins below the floating part, on a not before its border
        ga, gb = swap(-x['gp'], -x['gq']) if near == 'a' else swap(x['sp'], x['sq'])
        parts.append(Segments(a=a, b=b, na=na, nb=nb, oa=oa, ob=ob, ka=ka, kb=kb, ga=ga, gb=gb, w=w.copy(),
                              near=x['f' + near], far=x['f' + far], patch=patch[x['f' + far]],
                              va=va, vb=vb, vc=vc, vd=vd, kind=x['kind']))
    return Segments.join(parts)


# ------------------------------------------------------------------------------------------------
# things that depend on the shape only (kept while widths are being tuned)

class Topology:
    def __init__(self, s):
        self.i, self.j, self.ve, self.weld, self.open, self.shared = _edge_pairs(s)
        i, j = self.i, self.j
        self.na, self.nb = _far_normals(s, self.weld, i, j)
        shade = np.minimum(_dot(s.cn[i], self.na), _dot(s.cn[s.nx[i]], self.nb))
        self.hard = shade < COS_SOFT
        self.cos = _dot(s.fn[s.lf[i]], s.fn[s.lf[j]])
        self.sharp = np.minimum(shade, self.cos)        # what the eye sees: the break in the shading
        club = s.club[s.tf]
        self.worlds = {c: _World(s, np.flatnonzero(club == c)) for c in np.unique(club).tolist() if c != ALONE}
        size = float(np.linalg.norm(np.ptp(s.co, axis=0))) if s.nv else 1.0
        self.step = max(size * 1e-5, 1e-5)
        x = _stack([_crossings(s, w, self.step * 0.5) for w in self.worlds.values()])
        self.pierced = np.zeros(s.ne + s.nl + 1, bool)
        self.names, self.spots = s.nv, {}               # corners get numbers above those of the vertices
        self.piece = self._pieces(s, x)
        self.crossed = self._visible(s, x)
        self.gap, self.cross, self.rest = None, self.crossed, None
        self._parts = self._buried = None

    def _visible(self, s, x):
        if x is None:
            return None
        e = x['q'] - x['p']
        k = np.flatnonzero(x['real'] & (_dot(e, e) > (self.step * 0.5) ** 2) & ((x['pv'] != x['qv']) | (x['pv'] < 0)))
        x = self._split(s, {n: v[k] for n, v in x.items()})
        club = s.club[x['fa']]
        k = np.flatnonzero(~_hidden(self.worlds, (x['p'] + x['q']) * 0.5, x['nA'], x['nB'], self.step, club, club))
        return {n: v[k] for n, v in x.items()} if len(k) else None

    def _split(self, s, x):
        """Cuts the lines where they run into a third part, which may well hide only one end of them."""
        e = x['q'] - x['p']
        size = np.sqrt(_dot(e, e))
        d = e / np.maximum(size, 1e-30)[:, None]
        o = x['p'] + _norm(x['nA'] + x['nB'] + 1e-9) * self.step
        row, face = [], []
        skip = self.step * 0.1
        for k, (a, b, left, club, f1, f2) in enumerate(zip(*(c.tolist() for c in (
                o, d, size, s.club[x['fa']], x['fa'], x['fb'])))):
            world = self.worlds[club]
            for _ in range(64):
                tri, dist = world.tree.ray_cast(a, b, left)[2:]
                if tri is None:
                    break
                f = world.face[tri]
                if f != f1 and f != f2:
                    row.append(k), face.append(f)
                dist += skip
                a, left = [u + v * dist for u, v in zip(a, b)], left - dist
                if left <= 0:
                    break
        row, face = np.array(row, np.int64), np.array(face, np.int64)
        # where exactly the line passes the plane of that face
        n, c = s.fn[face], s.co[s.lv[s.ls[face]]]
        up = _dot(e[row], n)
        t = _dot(c - x['p'][row], n) / np.where(np.abs(up) < 1e-30, 1e-30, up)
        tol = 4.0 * self.step / np.maximum(size[row], 1e-30)
        m = np.flatnonzero((t > tol) & (t < 1.0 - tol) & (np.abs(up) > size[row] * 0.02))
        if not len(m):
            return x
        row, face, t = row[m], face[m], t[m]
        order = np.lexsort((t, row))
        row, face, t, tol = row[order], face[order], t[order], tol[m][order]
        m = np.r_[True, (row[1:] != row[:-1]) | (t[1:] - t[:-1] > tol[1:])]
        row, face, t = row[m], face[m], t[m]
        # the three lines that meet in such a corner find its name by the faces around it
        around = np.sort(np.stack([x['fa'][row], x['fb'][row], face], 1), 1).tolist()
        name = np.array([self.spots.setdefault(tuple(q), self.names + len(self.spots)) for q in around], np.int64)
        i, k = _expand(np.bincount(row, minlength=len(size)) + 1)
        first = np.searchsorted(row, np.arange(len(size)))[i] + k           # the cut each piece ends at
        head, tail = k == 0, np.r_[i[1:] != i[:-1], True]
        before, after = first - 1, np.minimum(first, len(t))
        t, name = np.r_[t, 0.0], np.r_[name, -1]
        x = _between({n: v[i] for n, v in x.items()}, np.where(head, 0.0, t[before]), np.where(tail, 1.0, t[after]))
        x['pv'], x['qv'] = np.where(head, x['pv'], name[before]), np.where(tail, x['qv'], name[after])
        return x

    def _pieces(self, s, x):
        """Hard edges, cut where they pierce other faces. Pieces sunk into other parts are left out, they
        can't be seen but would still darken what is next to them. The spots where crossing lines pass
        over an edge get their names here too. Returns (pair, from, to, corner at from, corner at to,
        faces that carry on seamlessly beyond the edge on this and on the other side). The same for open borders goes
        to self.border: (which, from, to, corners)."""
        i, j, weld = self.i, self.j, self.weld
        one = np.flatnonzero(self.hard & (i < j))       # every edge once
        side, other = np.r_[i[one], self.open], np.r_[j[one], self.open]
        if not len(side):
            none = np.zeros(0, np.int64)
            self.border = none, np.zeros(0), np.zeros(0), none, none
            return none, np.zeros(0), np.zeros(0), none, none, none, none
        va, vb = s.lv[side], s.lv[s.nx[side]]
        a, e = s.co[va], s.co[vb] - s.co[va]
        c = np.arange(len(side))
        C, T, V = [c, c], [np.zeros(len(c)), np.ones(len(c))], [weld[va], weld[vb]]
        if x is not None:
            loop, row = np.zeros(s.ne + s.nl + 1, np.int64), np.full(s.ne + s.nl + 1, -1)
            loop[self.ve] = np.arange(s.nl)             # one corner to stand for every mesh edge
            loop[self.ve[side]], row[self.ve[side]] = side, c
            pair = np.concatenate([x['pl'][:, :2], x['ql'][:, :2], x['pl'][:, 2:], x['ql'][:, 2:]])
            spot = np.concatenate([x['p'], x['q']] * 2)
            u, v = pair[:, 0], pair[:, 1]
            edge = np.where(s.nx[u] == v, self.ve[u], np.where(s.nx[v] == u, self.ve[v], -1))
            on = np.flatnonzero((edge >= 0) & (u >= 0))
            edge = edge[on]
            self.pierced[edge] = True
            u, v = s.lv[loop[edge]], s.lv[s.nx[loop[edge]]]
            d = s.co[v] - s.co[u]
            t, size = _closest_param(spot[on], s.co[u], d), np.sqrt(_dot(d, d))
            tol = np.maximum(self.step, size * 1e-4) * 0.5
            name = np.where(t * size < tol, weld[u], np.where((1 - t) * size < tol, weld[v], -1))
            k = np.flatnonzero(name < 0)
            if len(k):
                k = k[np.lexsort((t[k], edge[k]))]
                new = np.r_[True, (edge[k][1:] != edge[k][:-1]) | ((t[k][1:] - t[k][:-1]) * size[k][1:] > tol[k][1:])]
                name[k] = s.nv + np.cumsum(new) - 1
                self.names = s.nv + int(new.sum())
                k = k[new & (row[edge[k]] >= 0)]
                C.append(row[edge[k]]), T.append(t[k]), V.append(name[k])
            ends = np.full(len(spot), -1)
            ends[on] = name
            x['pv'], x['qv'], x['pw'], x['qw'] = ends.reshape(4, -1)
        C, T, V = np.concatenate(C), np.concatenate(T), np.concatenate(V)
        order = np.lexsort((T, C))
        C, T, V = C[order], T[order], V[order]
        k = np.flatnonzero(C[1:] == C[:-1])
        c, t0, t1, v0, v1 = C[k], T[k], T[k + 1], V[k], V[k + 1]
        f1, f2 = s.lf[side[c]], s.lf[other[c]]
        gone = np.ones(len(c), bool)
        for t in (0.5, 0.08, 0.92):
            r = np.flatnonzero(gone)
            gone[r] = _hidden(self.worlds, a[c[r]] + e[c[r]] * (t0[r] + (t1[r] - t0[r]) * t)[:, None],
                              s.fn[f1[r]], s.fn[f2[r]], self.step, s.club[f1[r]], s.club[f2[r]])
        m = ~gone & (c >= len(one))
        self.border = tuple(y[m] for y in (c - len(one), t0, t1, v0, v1))
        c, t0, t1, v0, v1, f1, f2 = (y[~gone & (c < len(one))] for y in (c, t0, t1, v0, v1, f1, f2))
        at, d, n1, n2 = a[c] + e[c] * ((t0 + t1) * 0.5)[:, None], e[c], s.fn[f1], s.fn[f2]
        on1 = self._next(at, n1, -_norm(np.cross(n1, d)), s.club[f1])
        on2 = self._next(at, n2, _norm(np.cross(n2, d)), s.club[f2])
        # the same pieces as seen from the face on the other side
        key = i * s.nl + j
        order = np.argsort(key)
        back = order[np.searchsorted(key[order], j[one[c]] * s.nl + i[one[c]])]
        same = weld[s.lv[i[back]]] == weld[va[c]]       # neighbours normally run the other way
        k = np.r_[one[c], back]
        return (k, np.r_[t0, np.where(same, t0, 1 - t1)], np.r_[t1, np.where(same, t1, 1 - t0)],
                np.r_[v0, np.where(same, v0, v1)], np.r_[v1, np.where(same, v1, v0)],
                np.r_[on1, on2], np.r_[on2, on1])

    def _next(self, p, n, out, club):
        """The face that continues a surface with normal n seamlessly beyond its edge at p, or -1."""
        h = self.step
        found = np.full(len(p), -1)
        start, back, club = (p + out * (h * 3.0) + n * h).tolist(), (-n).tolist(), club.tolist()
        for k, o in enumerate(start):
            world = self.worlds.get(club[k])
            if world is None:
                continue
            m, tri = world.tree.ray_cast(o, back[k], h * 2.0)[1:3]
            if m is not None and m[0] * back[k][0] + m[1] * back[k][1] + m[2] * back[k][2] < -0.9995:
                found[k] = world.face[tri]
        return found

    def set_gap(self, s, width_of):
        """Contacts within about a quarter of the chamfer; only redone when a width changes a lot. Edges of closed
        parts have a chamfer of their own that would be lost, they have to come closer than open borders."""
        side = np.unique(np.r_[self.i[self.hard & (self.cos < 0.9)], self.open])
        width, own = width_of(s.group[s.lf[side]]), self.own_width(s)[side]
        width = np.where(own != 0, own, width)          # a side that touches something decides for itself
        ok = (width > 0) & (s.club[s.lf[side]] != ALONE)
        side, width = side[ok], width[ok]
        gap = np.zeros(s.nl)
        gap[side] = 2.0 ** (np.ceil(np.log2(np.maximum(width, 1e-6) * 0.25) * 2.0) * 0.5)
        gap[side[~np.isin(side, self.open)]] *= HARD
        if self.gap is not None and np.array_equal(self.gap, gap):
            return
        self.gap = gap
        club = s.club[s.lf[side]]
        found = []
        for c, world in self.worlds.items():
            k = side[club == c]
            found.append(_contacts(s, world, self.weld, k, np.isin(k, self.open), gap[k], self.step * 0.5))
        self.rest = tuple(np.concatenate(r) for r in zip(*(rest for _, rest in found))) if found else None
        touch = _beside(self.crossed, _stack([x for x, _ in found]), s.nf)
        self.cross = _stack([self.crossed, self._visible(s, touch)])

    def own_width(self, s):
        """What was set by hand on the edge of every corner, 0 = nothing. Edges lying on each other share it."""
        w = s.width[s.le].astype(np.float64)
        w[self.i] = np.where(w[self.i] != 0, w[self.i], w[self.j])
        return w

    def parts(self, s):
        """For every face the connected part it belongs to and how big that is."""
        if self._parts is None:
            part = _components(s.nv, np.r_[s.lv, np.arange(s.nv)], np.r_[s.lv[s.nx], self.weld])
            order, start, _ = _groups(part)
            p = s.co[order]
            box = np.maximum.reduceat(p, start) - np.minimum.reduceat(p, start)
            size = np.zeros(s.nv)
            size[part[order][start]] = np.sqrt(_dot(box, box))
            face = part[s.lv[s.ls]]
            self._parts = face, size[face]
        return self._parts

    def buried(self, s, loops):
        """Which of these edges can't be seen from anywhere."""
        if self._buried is None:
            self._buried = np.full(s.nl, -1, np.int8)
        k = loops[self._buried[loops] < 0]
        if len(k):
            n, c = s.fn[s.lf[k]], s.club[s.lf[k]]
            self._buried[k] = _hidden(self.worlds, (s.co[s.lv[k]] + s.co[s.lv[s.nx[k]]]) * 0.5, n, n, self.step, c, c)
        return self._buried[loops] == 1

    def edges(self, s):
        """Pieces of the edges without those that disappear between parts: lined up flush, or resting on
        something. Returns (pair, from, to, corners at from and to, strength at from and to) and the pairs of
        faces that line up."""
        k, t0, t1, v0, v1, on1, on2 = self.piece
        full = np.ones(len(k))
        if not len(k):
            return self.piece[:5] + (full, full), (k, k)
        near, far = s.lf[self.i[k]], s.lf[self.j[k]]
        m1, m2 = on1 >= 0, on2 >= 0
        lined = np.r_[near[m1], far[m2]], np.r_[on1[m1], on2[m2]]
        k, t0, t1, v0, v1 = (c[~(m1 | m2)] for c in (k, t0, t1, v0, v1))
        turned = self.weld[s.lv[self.i[k]]] != self.weld[s.lv[self.j[k]]]
        return self._give_way(s, (k, t0, t1, v0, v1), self.i[k], self.j[k], turned), lined

    def borders(self, s):
        """The same for the open borders: (which, from, to, corners at from and to, strength at from and to)."""
        loop = self.open[self.border[0]]
        return self._give_way(s, self.border, loop, np.full(len(loop), -1), np.zeros(len(loop), bool))

    def _give_way(self, s, piece, i, j, turned):
        """Takes out what rests on something along the corners i or j. Turned: j runs the other way."""
        k, t0, t1, v0, v1 = piece
        full = np.ones(len(k))
        if self.rest is None or not len(self.rest[0]) or not len(k):
            return k, t0, t1, v0, v1, full, full
        loop = self.rest[0]
        rests = {}
        for l, *span in zip(*(c.tolist() for c in self.rest)):
            rests.setdefault(l, []).append(tuple(span))
        used = np.zeros(s.nl + 1, bool)
        used[loop] = True
        hit = used[i] | used[j]
        out = [[c[~hit]] for c in (k, t0, t1, v0, v1, full, full)]
        size = s.co[s.lv[s.nx[i]]] - s.co[s.lv[i]]
        slack = np.maximum(self.gap[i], np.where(j < 0, 0.0, self.gap[j])) * 0.35
        slack = np.minimum(slack / np.sqrt(np.maximum(_dot(size, size), 1e-30)), 0.1)
        new = []
        for q in np.flatnonzero(hit).tolist():
            other = rests.get(int(j[q]), ())
            spans = list(rests.get(int(i[q]), ())) + [(1 - b, 1 - a, d, c) if turned[q] else (a, b, c, d)
                                                      for a, b, c, d in other]
            at, end, e, name = float(t0[q]), float(t1[q]), float(slack[q]), int(v0[q])
            for a, b, c, d in sorted(spans):
                if a - e > at:
                    if a > end:
                        break
                    new.append((k[q], at, a, name, -1, 1.0, 1.0))
                if b <= at:
                    continue
                if min(c, d) < 0.95 and b - a > TINY:   # it gives way as the contact gets stronger
                    u, v = max(a, at), min(b, end)
                    p, r = (1.0 - c - (d - c) * (x - a) / (b - a) for x in (u, v))
                    new.append((k[q], u, v, name if u == at else -1, v1[q] if v == end else -1, p, r))
                at, name = b, -1
            if at + e < end:
                new.append((k[q], at, end, name, v1[q], 1.0, 1.0))
        if new:
            for c, y in zip(out, zip(*new)):
                c.append(np.array(y, c[0].dtype))
        return tuple(np.concatenate(c) for c in out)


def _hidden(worlds, p, n1, n2, step, c1, c2):
    """True where a point just off a line between two faces can only see the inside of surfaces.
    c1, c2 are the clubs of the faces, whatever belongs to others is looked through."""
    mid = _norm(n1 + n2 + 1e-9)
    side = _norm(np.cross(n1, n2) + 1e-9)
    dirs = [d.tolist() for d in (mid, n1, n2, _norm(mid + side * 0.7), _norm(mid - side * 0.7))]
    out = np.zeros(len(p), bool)
    casts = {}
    for k, (o, a, b) in enumerate(zip((p + mid * step).tolist(), c1.tolist(), c2.tolist())):
        if (a, b) not in casts:
            casts[a, b] = _caster([worlds[c].tree.ray_cast for c in {a, b} if c in worlds])
        cast = casts[a, b]
        for rays in dirs:
            d = rays[k]
            n = cast(o, d)[1]
            if n is None or n[0] * d[0] + n[1] * d[1] + n[2] * d[2] < 0.0:
                break                                   # open sky or an outer side: visible
        else:
            out[k] = True
    return out


def _caster(casts):
    """One ray_cast for several trees."""
    if len(casts) == 1:
        return casts[0]

    def nearest(o, d):
        hits = [h for h in (cast(o, d) for cast in casts) if h[0] is not None]
        return min(hits, key=lambda h: h[3]) if hits else (None, None, None, None)
    return nearest


# ------------------------------------------------------------------------------------------------
# which face can be shaded by which segment

def _spread(s, seg, fi, fj, reach, h, f):
    """Let every band flow over the connected surface, line h from face f on. Returns (segment, face)."""
    src, dst = s.lf[fi], s.lf[fj]
    order = np.argsort(src, kind='stable')
    fi, dst = fi[order], dst[order]
    count = np.bincount(src, minlength=s.nf)
    first = np.cumsum(count) - count
    ea = s.co[s.lv[fi]]
    ed = s.co[s.lv[s.nx[fi]]] - ea
    sd = seg.b - seg.a

    H, F = [h], [f]
    seen = np.sort(h * s.nf + f)
    while len(h):
        own, k = _expand(count[f])
        h2, e = h[own], first[f[own]] + k
        d = _seg_seg(seg.a[h2], sd[h2], ea[e], ed[e])
        m = d < reach[h2]
        h2, f2 = h2[m], dst[e[m]]
        H.append(h2), F.append(f2)
        key = np.unique(h2 * s.nf + f2)
        at = np.minimum(np.searchsorted(seen, key), len(seen) - 1)
        key = key[seen[at] != key]
        seen = np.sort(np.concatenate([seen, key]))
        h, f = key // s.nf, key % s.nf
    key = np.unique(np.concatenate(H) * s.nf + np.concatenate(F))
    return key // s.nf, key % s.nf


def _tame(s, seg, patch):
    """A crease that is only a speck long doesn't deserve a big round spot: the width is limited to four
    times the length of the whole line between the same two surfaces."""
    e = seg.b - seg.a
    size = np.sqrt(_dot(e, e))
    k = np.flatnonzero(size < seg.w)
    k = np.flatnonzero(np.isin(patch[seg.near], patch[seg.near[k]])) if len(k) else k
    if not len(k):
        return
    n = len(k)
    ends = np.round(np.concatenate([seg.a[k], seg.b[k]]) / 1e-4).astype(np.int64)
    sides = np.tile(np.c_[patch[seg.near[k]], seg.patch[k]], (2, 1))
    order = np.lexsort(np.c_[ends, sides].T)
    row = np.c_[ends, sides][order]
    same = (row[1:] == row[:-1]).all(1)
    line = _components(n, order[:-1][same] % n, order[1:][same] % n)
    total = np.bincount(line, weights=size[k], minlength=n)[line]
    seg.w[k] = np.minimum(seg.w[k], total * 4.0)


def _inward(s, seg):
    return _norm(np.cross(s.fn[seg.near], seg.b - seg.a))


def _right_side(s, seg, inward, h, f):
    """Where a crease runs out in a smooth surface the band could flow around its end and come back
    to the other side of the same crease. Faces that lie there entirely are dropped."""
    mid = np.add.reduceat(s.co[s.lv], s.ls, axis=0) / s.lt[:, None]
    e = seg.b - seg.a
    k = np.flatnonzero((seg.kind[h] == EDGE) & (f != seg.near[h]))
    hh = h[k]
    unit = _norm(e[hh])
    away = mid[seg.far[hh]] - seg.a[hh]
    out = inward[hh] - _norm(away - unit * _dot(away, unit)[:, None])

    def beside(k, hh, out, p):
        return _dot(p - seg.a[hh] - e[hh] * _closest_param(p, seg.a[hh], e[hh])[:, None], out)
    wrong = beside(k, hh, out, mid[f[k]]) <= 0
    k, hh, out = k[wrong], hh[wrong], out[wrong]
    own, c = _expand(s.lt[f[k]])
    far = beside(own, hh[own], out[own], s.co[s.lv[s.ls[f[k]][own] + c]])
    ok = np.ones(len(h), bool)
    if len(k):
        ok[k] = np.maximum.reduceat(far, np.cumsum(s.lt[f[k]]) - s.lt[f[k]]) > seg.w[hh] * 0.05
    return ok


def _opposite(s, seg, h, f, ahead, inward):
    """Pairs of lines whose bands grow towards each other: line h goes ahead on face f, the others inward on
    theirs. Returns (line, other, how directly they face, distance, direction of the line)."""
    n = len(seg)
    order = np.argsort(seg.near, kind='stable')
    count = np.bincount(seg.near, minlength=s.nf)
    first = np.cumsum(count) - count
    ev = seg.b - seg.a
    found = []
    total = np.cumsum(count[f])
    lo = 0
    while lo < len(f):                                  # in portions, crowded faces have a lot of pairs
        hi = max(int(np.searchsorted(total, (total[lo - 1] if lo else 0) + 3000000)), lo + 1)
        own, k = _expand(count[f[lo:hi]])
        own += lo
        a, b = h[own], order[first[f[own]] + k]
        facing = -_dot(ahead[own], inward[b])
        k = np.flatnonzero(facing > 0.64)               # opposite sides only, corners stay free
        a, b, facing, own = a[k], b[k], facing[k], own[k]
        d = _seg_seg(seg.a[a], ev[a], seg.a[b], ev[b])
        k = np.flatnonzero(d < 2.0 * seg.w[a])
        found.append((a[k], b[k], facing[k], d[k], own[k]))
        lo = hi
    none = np.zeros(0, np.int64)
    a, b, facing, d, own = (np.concatenate(x) for x in zip(*found)) if found else (none, none, none, none, none)
    _, k = np.unique(a * n + b, return_index=True)      # met on several faces
    return a[k], b[k], facing[k], d[k], ahead[own[k]]


def _three_sides(seg, home, corners):
    """Returns a test for pairs of lines: are the face between them and the ones beyond them three different surfaces,
    or at least three different sides of the corner the lines meet in?"""
    c, n = corners, len(seg)
    m = (c.near_a == c.near_b) & (c.far_a != c.near_a) & (c.far_b != c.near_b) & (c.far_a != c.far_b)
    key = np.unique((c.a * n + c.b)[m])

    def test(a, b):
        u, v, x, y = seg.patch[a], seg.patch[b], home[a], home[b]
        out, look = (x == y) & (u != x) & (v != y) & (u != v), a * n + b
        return out | (key[np.minimum(np.searchsorted(key, look), len(key) - 1)] == look) if len(key) else out
    return test


def _merging(seg, inward, apart, a, b, gap):
    """How much the edges a and b on both sides of a narrow face act as a single one, 0 to 1. Where an edge
    splits into two, or a face is just a cut-off edge, one chamfer has to run over all of it. The faces beside
    it have to be wider than that (a thin rod is no edge), and those of a thin sheet stay apart: nothing that
    lies behind may show in front."""
    # the same edges as seen from the other side
    twin, k = np.full(len(seg), -1), np.flatnonzero(seg.kind == EDGE)
    both = np.stack([seg.near[k], seg.far[k]]), np.stack([seg.va[k], seg.vb[k]])
    row = np.concatenate([np.sort(x, axis=0) for x in both])
    order = np.lexsort(row)
    p, q = order[:-1], order[1:]
    same = (row[:, p] == row[:, q]).all(0)
    twin[k[p[same]]], twin[k[q[same]]] = k[q[same]], k[p[same]]
    room = np.full(len(seg), np.inf)
    np.minimum.at(room, a, gap)
    m = np.flatnonzero(apart(a, b) & (twin[a] >= 0) & (twin[b] >= 0))
    i, j = a[m], b[m]
    far = _norm(seg.na + seg.nb)
    turn = _dot(far, inward)
    x = np.clip((_dot(far[i], far[j]) + 0.57) / 0.3, 0.0, 1.0)          # up to 105 degrees, nothing from 125 on
    y = np.clip(np.minimum(room[twin[i]], room[twin[j]]) / np.maximum(gap[m], 1e-9) - 1.0, 0.0, 1.0)
    out = np.zeros(len(a))
    out[m] = x * x * (3.0 - 2.0 * x) * y * (turn[i] * turn[j] > 0)
    return out


def _echoes(s, seg, patch, inward, a, b, h, f):
    """Lines whose band runs on beyond the other edge of their face. Returns for every line and surface it
    reaches: the line, the first face there, the way ahead on it and a direction that is straight ahead on both
    sides of that edge. Then the pairs (row of that list, face)."""
    n = s.nf
    ahead = _norm(np.cross(s.fn[seg.far[b]], seg.a[b] - seg.b[b]))      # away from the edge that is crossed
    key, first, own = np.unique(a * n + patch[seg.far[b]], return_index=True, return_inverse=True)
    ahead = np.stack([np.bincount(own.ravel(), weights=ahead[:, c], minlength=len(key)) for c in range(3)], 1)
    line = key // n
    along = _norm(seg.b[line] - seg.a[line])
    ahead = _norm(ahead - along * _dot(ahead, along)[:, None])
    half = _norm(ahead + inward[line])
    half /= np.maximum(_dot(half, inward[line]), 0.35)[:, None]
    row = np.searchsorted(key, h * n + patch[f])
    m = row < len(key)
    m[m] = key[row[m]] == (h * n + patch[f])[m]
    return line, seg.far[b[first]], ahead, half, row[m], f[m]


def _fit_to_faces(s, seg, apart, h, f, ahead, inward):
    """Bands growing towards each other on a narrow face meet in its middle instead of overlapping.

    The room beside a line changes along it (tapered strips, spikes, a small part next to a long edge),
    so it is measured where neighbours begin and end, then wherever it still bends, and the line is cut
    into pieces with a linear width. Returns (segment, from, to, width at from, width at to)."""
    n = len(seg)
    ev = seg.b - seg.a
    h, g, facing, gap, ahead = _opposite(s, seg, h, f, ahead, inward)
    soft = np.clip((facing - 0.64) / 0.26, 1e-3, 1.0)
    soft *= np.maximum(1.0 - _merging(seg, inward, apart, h, g, gap), 1e-3)
    all_ = np.arange(n)
    if not len(h):
        return all_, np.zeros(n), np.ones(n), seg.w, seg.w

    # both sides of a crossing line are stored one block after the other and share their samples
    cross = np.flatnonzero(seg.kind >= CROSS)
    lead, twin, turned = all_.copy(), np.full(n, -1), np.zeros(n, bool)
    c1, c2 = cross[:len(cross) // 2], cross[len(cross) // 2:]
    lead[c2], twin[c1] = c1, c2
    turned[c2] = _dot(ev[c1], ev[c2]) < 0
    lines = np.unique(lead[h])
    row = np.full(n, -1)
    row[lines] = np.arange(len(lines))
    size = np.sqrt(np.maximum(_dot(ev, ev), 1e-30))
    full = seg.w[lines]
    grid = np.maximum(np.ceil(size[lines] / (0.25 * full)), 1.0)

    # stretch of the line every neighbour has a say in
    back = turned[h]
    t0 = _dot(seg.a[g] - seg.a[h], ev[h]) / size[h] ** 2
    t1 = _dot(seg.b[g] - seg.a[h], ev[h]) / size[h] ** 2
    t0, t1 = np.where(back, 1 - t0, t0), np.where(back, 1 - t1, t1)
    lo, hi, pad = np.minimum(t0, t1), np.maximum(t0, t1), seg.w[h] / size[h]
    r = row[lead[h]]
    lo2, hi2 = np.clip(lo - pad, 0, 1) + 2 * r - 1e-9, np.clip(hi + pad, 0, 1) + 2 * r + 1e-9
    second = lead[h] != h

    def measure(R, T):
        """Room at the samples (line R, position T), sorted, for both sides of the line."""
        at = 2 * R + T
        i0 = np.searchsorted(at, lo2, 'left')
        own, k = _expand(np.searchsorted(at, hi2, 'right') - i0)
        k += i0[own]
        hh, gg = h[own], g[own]
        v = seg.a[hh] + ev[hh] * np.where(turned[hh], 1 - T[k], T[k])[:, None]
        q = seg.a[gg] + ev[gg] * _closest_param(v, seg.a[gg], ev[gg])[:, None] - v
        qq = _dot(q, q)
        touch = np.flatnonzero(qq < 1e-14)              # a shared corner: look a little further in
        if len(touch):
            hh, gg, v = hh[touch], gg[touch], v[touch]
            d = _norm(seg.a[hh] + ev[hh] * 0.5 - v) * np.minimum(size[hh] * 0.5, seg.w[hh] * 0.25)[:, None]
            v = v + d
            q[touch] = seg.a[gg] + ev[gg] * _closest_param(v, seg.a[gg], ev[gg])[:, None] - v
            qq[touch] = _dot(q[touch], q[touch])
        x, y = _dot(q, ahead[own]), -_dot(q, inward[g[own]])
        ok = np.flatnonzero((x > 1e-9) & (y > 1e-9))
        own, k = own[ok], k[ok]
        out = np.concatenate([full[R], full[R]])
        return _group_min(out, k + second[own] * len(R), qq[ok] / (2.0 * x[ok] * soft[own])).reshape(2, -1)

    every = np.arange(len(lines))
    R = np.r_[r, r, r, r, every, every]
    T = np.r_[np.clip(np.r_[lo - pad, lo, hi, hi + pad], 0, 1), np.zeros(len(lines)), np.ones(len(lines))]
    key = np.unique(R * 2.0 ** 24 + np.round(T * grid[R]))
    R = (key // 2 ** 24).astype(np.int64)
    T = (key % 2 ** 24) / grid[R]
    W = measure(R, T)
    live = np.ones(len(R), bool)
    for _ in range(7):                                  # split until every stretch is straight
        i = np.flatnonzero((R[1:] == R[:-1]) & (live[1:] | live[:-1]) & ((T[1:] - T[:-1]) * grid[R[1:]] > 1.5)
                           & (np.abs(W[:, 1:] - W[:, :-1]) > 0.05 * full[R[1:]]).any(0))
        if not len(i):
            break
        t = (T[i] + T[i + 1]) * 0.5
        w = measure(R[i], t)
        bent = (np.abs(w - (W[:, i] + W[:, i + 1]) * 0.5) > 0.05 * full[R[i]]).any(0)
        i, t, w = i[bent], t[bent], w[:, bent]
        live = np.insert(np.zeros(len(R), bool), i + 1, True)
        R, T, W = np.insert(R, i + 1, R[i]), np.insert(T, i + 1, t), np.insert(W, i + 1, w, axis=1)

    # a fillet can't be much bigger than the step it sits on
    pair = twin[lines[R]] >= 0
    small = W < full[R] * 0.999
    W = np.where(pair & small[::-1], np.minimum(W, W[::-1] * 3.0), W)
    W = np.maximum(W, full[R] * 0.02 + 1e-7)
    # forget samples a straight line already explains
    idle, odd = 0, 1
    while idle < 2:
        i = np.arange(len(T))
        begin = np.r_[True, R[1:] != R[:-1]]
        rank = i - np.maximum.accumulate(np.where(begin, i, 0))
        j = np.flatnonzero(~begin & ~np.r_[begin[1:], True] & (rank % 2 == odd))
        x = (T[j] - T[j - 1]) / np.maximum(T[j + 1] - T[j - 1], 1e-30)
        gone = j[(np.abs(W[:, j - 1] * (1 - x) + W[:, j + 1] * x - W[:, j]) < 0.05 * full[R[j]]).all(0)]
        idle, odd = 0 if len(gone) else idle + 1, 1 - odd
        keep = np.ones(len(T), bool)
        keep[gone] = False
        R, T, W = R[keep], T[keep], W[:, keep]

    rest = np.ones(n, bool)
    rest[lines] = False
    rest[twin[lines][twin[lines] >= 0]] = False
    rest = np.flatnonzero(rest)
    out = [(rest, np.zeros(len(rest)), np.ones(len(rest)), seg.w[rest], seg.w[rest])]
    j = np.flatnonzero(R[1:] == R[:-1])
    out.append((lines[R[j]], T[j], T[j + 1], W[0, j], W[0, j + 1]))
    j = j[twin[lines[R[j]]] >= 0]
    o = twin[lines[R[j]]]
    m = turned[o]
    out.append((o, np.where(m, 1 - T[j + 1], T[j]), np.where(m, 1 - T[j], T[j + 1]),
                np.where(m, W[1, j + 1], W[1, j]), np.where(m, W[1, j], W[1, j + 1])))
    return tuple(np.concatenate(x) for x in zip(*out))


def _group_min(target, idx, val):
    if len(idx):
        order, start, _ = _groups(idx)
        i = idx[order][start]
        target[i] = np.minimum(target[i], np.minimum.reduceat(val[order], start))
    return target


def _cut_pieces(seg, part, t0, t1):
    """Segments of the pieces; only the outer ends keep their corner."""
    head, tail = t0 == 0.0, t1 == 1.0
    kw = {k: getattr(seg, k)[part] for k in ('w', 'near', 'far', 'patch', 'kind')}
    for p, q in (('a', 'b'), ('na', 'nb'), ('oa', 'ob'), ('ka', 'kb'), ('ga', 'gb')):
        u = getattr(seg, p)[part]
        d = getattr(seg, q)[part] - u
        x, y = (u + d * (c[:, None] if d.ndim > 1 else c) for c in (t0, t1))
        kw[p], kw[q] = (_norm(x), _norm(y)) if p in ('na', 'oa') else (x, y)
    for v, end in (('va', head), ('vb', tail), ('vc', head), ('vd', tail)):
        kw[v] = np.where(end, getattr(seg, v)[part], -1)
    return Segments(**kw)


def _knives(s, seg, patch, first):
    """The normals on both sides of a thin edge nearly cancel out, whatever else is around would take over.
    Such edges get a third side that points straight away from them, just strong enough to keep the sum
    at a length of one. Returns (rows of seg, the extra segments)."""
    out = []
    for o, n in ((seg.oa, seg.na), (seg.ob, seg.nb)):
        half = np.sqrt(np.clip((1.0 + _dot(o, n)) * 0.5, 0, 1))         # cosine of half the angle in between
        out.append(np.maximum(1.0 - 2.0 * half, 0.0))
    k = np.flatnonzero((np.maximum(*out) > 0.2) & (seg.kind != FLAT))
    if not len(k):
        return k, None
    kw = {f: getattr(seg, f)[k] for f in Segments.FIELDS}
    # straight ahead: away from both faces at an outer edge, away from the line in a corner
    ahead = np.cross(s.fn[seg.near[k]], seg.b[k] - seg.a[k])
    ahead = _norm(ahead) * np.where(seg.kind[k] >= CROSS, 1.0, -1.0)[:, None]
    for f, o, n, m in (('na', seg.oa, seg.na, out[0]), ('nb', seg.ob, seg.nb, out[1])):
        kw[f] = _norm(o[k] + n[k] + ahead * 0.02) * m[k][:, None]
    u, v = patch[seg.near[k]], seg.patch[k]
    _, pair = np.unique(np.minimum(u, v) * (first + 1) + np.maximum(u, v), return_inverse=True)
    kw['patch'] = first + pair.ravel()
    return k, Segments(**kw)


def _near_box(s, seg, reach, g, f):
    """Can the band of g touch face f at all?"""
    p = s.co[s.lv]
    lo = np.minimum.reduceat(p, s.ls, axis=0)[f] - reach[g][:, None]
    hi = np.maximum.reduceat(p, s.ls, axis=0)[f] + reach[g][:, None]
    a, b = seg.a[g], seg.b[g]
    return ((np.minimum(a, b) <= hi) & (np.maximum(a, b) >= lo)).all(1)


class _Sides:
    """Which faces around a corner form one side of it. As a rule that is everything that belongs to the same smooth
    surface, but such a surface may well come back to the corner from somewhere else. Then it counts as two."""

    def __init__(self, s, weld, seg, patch, fi, fj):
        n = len(seg)
        # around a vertex: faces that are connected there without an edge in between
        turned = weld[s.lv[fi]] != weld[s.lv[fj]]
        near, far = np.where(turned, s.nx[fj], fj), np.where(turned, fj, s.nx[fj])
        sector = _components(s.nl, np.r_[fi, s.nx[fi]], np.r_[near, far])
        own = weld[s.lv].astype(np.int64) * s.nf + s.lf
        order = np.argsort(own, kind='stable')
        own = own[order]

        name = np.r_[seg.va, seg.vb, seg.vc, seg.vd]
        k = np.flatnonzero(name >= 0)
        line, m = k % n, len(k)
        self.nf, self.base = s.nf, s.nf + int(max(seg.patch.max(), 0)) + 1
        face = np.r_[seg.near[line], self.beyond(seg)[line]]
        self.key, first, node = np.unique(
            np.tile(name[k], 2) * self.base + face, return_index=True, return_inverse=True)
        node, count = node.ravel(), len(self.key)
        surface = np.r_[patch[seg.near[line]], seg.patch[line]][first]
        corner, face = self.key // self.base, self.key % self.base
        look = corner * s.nf + face
        at = np.minimum(np.searchsorted(own, look), max(s.nl - 1, 0))
        there = np.where((face < s.nf) & (own[at] == look), sector[order[at]], -1)
        # faces of the same surface are one side, unless there is an edge or a line between them
        order, start, size = _groups(corner * self.base + surface)
        crowded = size > 64
        item, k = _expand(np.where(crowded, 0, size))
        a, k2 = _expand(size[item])
        a, b = order[(start[item] + k)[a]], order[start[item[a]] + k2]
        m2 = a < b
        a, b = a[m2], b[m2]
        lines = np.unique(np.minimum(node[:m], node[m:]) * count + np.maximum(node[:m], node[m:]))
        pair = a * count + b
        cut = lines[np.minimum(np.searchsorted(lines, pair), len(lines) - 1)] == pair if len(lines) else pair < 0
        same = ~cut & ((there[a] == there[b]) | (there[a] < 0) | (there[b] < 0))
        i, k = _expand(np.where(crowded, size - 1, 0))
        self.side = _components(count, np.r_[a[same], order[start[i]]], np.r_[b[same], order[start[i] + 1 + k]])
        self.count, self.corner, self.surface = count, corner, surface
        self.names = (corner * self.base + surface)[order[start]] if count else corner
        self.first = self.side[order[start]] if count else corner

    def beyond(self, seg):
        """The far face of every line, something else where there is none."""
        return np.where((seg.far >= 0) & (seg.patch < self.nf), seg.far, self.nf + seg.patch)

    def of(self, corner, face):
        """Number of the side a face lies on in that corner, -1 if it isn't there."""
        return self._find(self.key, self.side, corner, face)

    def on(self, corner, surface):
        """The same for a surface, the first one if it has several sides there."""
        return self._find(self.names, self.first, corner, surface)

    def _find(self, keys, values, corner, what):
        if not self.count:
            return np.full(len(corner), -1)
        look = corner * self.base + what
        i = np.minimum(np.searchsorted(keys, look), len(keys) - 1)
        return np.where((corner >= 0) & (what < self.base) & (keys[i] == look), values[i], -1)


class _Corners:
    """Ordered pairs of lines a, b that end in the same corner."""
    # tail_a, tail_b  whether the line ends there or begins       name            the corner
    # near_a, near_b  the sides of the corner the lines lie on    far_a, far_b    the ones behind them

    def __init__(self, seg, sides):
        n = len(seg)
        ends, line = np.r_[seg.va, seg.vb, seg.vc, seg.vd], np.tile(np.arange(n), 4)
        k = np.flatnonzero(ends >= 0)
        order, start, size = _groups(ends[k])
        k = k[order]
        size = np.where(size > 256, 0, size)            # needle cushions: leave alone
        item, own = _expand(size)
        row = start[item] + own
        own, p = _expand(size[item])
        a, b = k[row[own]], k[start[item[own]] + p]
        ta, tb = (a // n) % 2, (b // n) % 2
        _, p = np.unique((line[a] * n + line[b]) * 4 + ta * 2 + tb, return_index=True)
        a, b = a[p], b[p]
        self.a, self.b, self.tail_a, self.tail_b, self.name = line[a], line[b], ta[p] == 1, tb[p] == 1, ends[a]
        near, far = sides.of(ends, seg.near[line]), sides.of(ends, sides.beyond(seg)[line])
        self.near_a, self.far_a, self.near_b, self.far_b = near[a], far[a], near[b], far[b]


class _Crowd:
    """Where an outline turns only a little, the two sides behind it point almost the same way. Added up they
    would make a dark spot of every corner, so in a corner each side counts the less the more of the others
    point its way. A side that is only a narrow tip there counts less, too."""

    def __init__(self, seg, sides, turns):
        n = len(seg)
        name = np.r_[seg.va, seg.vb, seg.vc, seg.vd]
        k = np.flatnonzero(name >= 0)
        line, tail = k % n, (k // n % 2 == 1)[:, None]
        key = np.r_[sides.of(name[k], seg.near[line]), sides.of(name[k], sides.beyond(seg)[line])]
        normal = np.concatenate([np.where(tail, v[line], u[line]) for u, v in ((seg.oa, seg.ob), (seg.na, seg.nb))])
        self.key, own = np.unique(key, return_inverse=True)
        own, m = own.ravel(), len(self.key)
        normal = _norm(np.stack([np.bincount(own, weights=normal[:, c], minlength=m) for c in range(3)], 1))
        there = np.zeros(m)
        np.maximum.at(there, own, np.tile(np.r_[seg.ka, seg.kb, seg.ka, seg.kb][k], 2))
        # only plain corners, where three sides meet in three lines: there every side is felt on both others
        _, start, size = _groups(sides.corner[self.key])            # they are numbered corner by corner
        corner = np.repeat(np.arange(len(size)), size)
        lines = np.bincount(corner[np.unique(own[:len(k)] * m + own[len(k):]) // max(m, 1)], minlength=len(size))
        item, k = _expand(np.where((size == 3) & (lines == 6), 3, 0))
        a, k2 = _expand(size[item])
        a, b = (start[item] + k)[a], start[item[a]] + k2
        same = np.where(a != b, np.maximum(_dot(normal[a], normal[b]), 0.0) * there[b], 0.0)
        share = np.ones(m)
        np.minimum.at(share, np.searchsorted(self.key, turns.side), turns.share)
        self.weight = share / (1.0 + np.bincount(a, weights=same, minlength=m))
        if m:                                           # corners where not all sides count the same
            lo, hi = np.minimum.reduceat(self.weight, start), np.maximum.reduceat(self.weight, start)
            self.uneven = sides.corner[self.key][start][hi > lo * 1.02]
        else:
            self.uneven = self.key

    def factor(self, far, home):
        """Strength of one side of a corner on faces of another one, 1 if one of them isn't there."""
        out = np.ones(len(far))
        if len(self.key):
            i, j = (np.minimum(np.searchsorted(self.key, x), len(self.key) - 1) for x in (far, home))
            m = (far >= 0) & (home >= 0)
            out[m] = self.weight[i[m]] / self.weight[j[m]]
        return out


def _even_corners(seg, sides, crowd, part, t0, t1, wa, wb):
    """Lets the strength of a line change towards its corners, within the band of the lines it meets there.
    Returns the pieces, cut where that begins, the strength at both ends of each, the number of the piece it was
    cut from, and the widths at both ends of the uncut lines."""
    n = len(seg)
    size = np.sqrt(np.maximum(_dot(seg.b - seg.a, seg.b - seg.a), 1e-30))
    root, change = np.arange(len(part)), []
    for t, u, w, v1, v2 in ((t0, 0.0, wa, seg.va, seg.vc), (t1, 1.0, wb, seg.vb, seg.vd)):
        width = seg.w.copy()                            # what is left of it at that end
        width[part[t == u]] = w[t == u]
        f, g = (crowd.factor(sides.of(v, sides.beyond(seg)), sides.of(v, seg.near)) - 1.0 for v in (v1, v2))
        uneven = np.isin(v1, crowd.uneven) | np.isin(v2, crowd.uneven)
        change.append((np.where(np.abs(f) >= np.abs(g), f, g), width, uneven))
    name = np.r_[seg.va, seg.vb]
    order, start, count = _groups(name)
    width = np.r_[change[0][1], change[1][1]]
    mean = np.empty(2 * n)
    mean[order] = np.repeat(np.add.reduceat(width[order], start) / count, count) if n else 0.0
    reach = np.clip(np.where(name >= 0, mean, width) / np.r_[size, size], 1e-9, 1.0).reshape(2, n)
    for (_, _, uneven), cut in zip(change, (reach[0], 1.0 - reach[1])):
        c = cut[part]
        k = np.flatnonzero(uneven[part] & (c > t0 + 1e-4) & (c < t1 - 1e-4))
        c = c[k]
        w = wa[k] + (wb[k] - wa[k]) * (c - t0[k]) / (t1[k] - t0[k])
        part, t0, wa, root = np.r_[part, part[k]], np.r_[t0, c], np.r_[wa, w], np.r_[root, root[k]]
        t1, wb = np.r_[t1, t1[k]], np.r_[wb, wb[k]]
        t1[k], wb[k] = c, w
    even = [1.0 + change[0][0][part] * np.clip(1.0 - t / reach[0, part], 0, 1)
            + change[1][0][part] * np.clip(1.0 - (1.0 - t) / reach[1, part], 0, 1) for t in (t0, t1)]
    return part, t0, t1, wa, wb, np.stack(even), root, np.stack([change[0][1], change[1][1]])


class _Turns:
    """How the surface beside a line goes on around the ends of that line, up to the next one that leaves the corner:
    the face there, and how much of its band arrives at it."""

    def __init__(self, seg, corners, inward):
        c = corners
        self.near, self.n = seg.near, max(len(seg), 1)
        m = (c.near_a == c.near_b) & (c.far_a != c.far_b)
        a, b, ta, tb, corner, side, far = (v[m] for v in (c.a, c.b, c.tail_a, c.tail_b, c.name, c.near_a, c.far_a))
        along = _norm(seg.b - seg.a)
        out = along[b] * np.where(tb, -1.0, 1.0)[:, None]
        x, y = _dot(out, along[a]) * np.where(ta, -1.0, 1.0), _dot(out, inward[a])
        key, angle = corner * self.n + a, np.arctan2(y, x) % (2.0 * np.pi)
        order = np.lexsort((angle, key))
        k = order[np.r_[True, key[order][1:] != key[order][:-1]]] if len(order) else order
        self.key, self.face = key[k], seg.near[b[k]]
        # where a line runs into an edge at a small angle, the side in between is just a tip. If the two others nearly
        # go on from each other, it should not leave a spot there
        self.side = side[k]
        beside = _dot(np.where(ta[:, None], seg.nb[a], seg.na[a]), np.where(tb[:, None], seg.nb[b], seg.na[b]))[k]
        tip = np.clip(1.0 - angle[k] / TIP, 0.0, 0.9) * np.clip(2.0 * beside, 0.0, 1.0)
        self.share = 1.0 - tip * ((seg.kind[a[k]] >= CROSS) != (seg.kind[b[k]] >= CROSS))
        x, y = x[k], y[k]
        self.arrives = np.clip(y / np.sqrt(np.maximum(1.0 - np.maximum(x, 0.0) ** 2, 1e-12)), 0.0, 1.0)
        # up to a right angle the band of a line covers all of its side by itself
        k = k[(x > -0.01) & (self.arrives > 0.98)]
        self.count = int(max(c.far_a.max(), c.near_a.max())) + 2 if len(c.a) else 1
        self.pair, first = np.unique(side[k] * self.count + far[k], return_index=True)
        k = k[first]
        self.line, self.tail, self.next = a[k], ta[k].astype(np.int64), out[k]
        self.away = along[a[k]] * np.where(ta[k], -1.0, 1.0)[:, None]
        self.strength = np.stack([seg.ka, seg.kb])

    def of(self, corner, line):
        if not len(self.key):
            return self.near[line], np.ones(len(line))
        look = corner * self.n + line
        i = np.minimum(np.searchsorted(self.key, look), len(self.key) - 1)
        m = self.key[i] == look
        return np.where(m, self.face[i], self.near[line]), np.where(m, self.arrives[i], 1.0)

    def spare(self, home, far, line, tail, away, width):
        """True for entries of a corner that add nothing: a line of the side itself has the same surface behind it and
        its band covers all of that side. away is the direction in which the line they belong to leaves the corner."""
        if not len(self.pair):
            return np.zeros(len(home), bool)
        look, tail = home * self.count + far, tail.astype(np.int64)
        i = np.minimum(np.searchsorted(self.pair, look), len(self.pair) - 1)
        m = (home >= 0) & (far >= 0) & (self.pair[i] == look)
        for x in (width, self.strength):
            m &= x[self.tail[i], self.line[i]] > 0.95 * x[tail, line]
        return m & (_dot(away, self.away[i]) < 0.55) & (_dot(away, self.next[i]) < 0.55)


def _links(s, seg, corners, turns, line, ends, root):
    """At a corner the third side has to fade in identically on both faces of every edge. Returns pairs
    (a, b, b sticks out of a's face, side a lies on, corner): wherever a shades a face, b has to be felt as well.
    Pieces with the same root stand for each other. line is the uncut line every segment comes from, ends the
    widths at both ends of those."""
    a, b, tail, home = corners.a, corners.b, corners.tail_b, corners.near_a
    cross, other = seg.kind[a] >= CROSS, seg.kind[b] >= CROSS
    strong = np.where(tail, seg.kb[b], seg.ka[b]) > 0.75
    m = (home != corners.near_b) & (home != corners.far_b) & (cross | ~other) & strong
    a, b, tail, home, corner, pierce, far = (v[m] for v in (
        a, b, tail, home, corners.name, cross & ~other, corners.far_b))
    # an edge that pierces a face only counts on the side it sticks out, one that rests on it has to stand up
    away = _norm((seg.b[b] - seg.a[b]) * np.where(tail, -1.0, 1.0)[:, None])
    m = ~pierce | (_dot(away, s.fn[seg.near[a]]) > np.where(seg.kind[a] == TOUCH, 0.3, -1e-3))
    m &= ~turns.spare(home, far, line[b], tail, away, ends)
    a, b, home, corner, pierce = root[a[m]], root[b[m]], home[m], corner[m], pierce[m]
    order, start, size = _groups(root)
    own, k = _expand(size[a] * size[b])
    a, b = a[own], b[own]
    return order[start[a] + k // size[b]], order[start[b] + k % size[b]], pierce[own], home[own], corner[own]


def _fillers(s, seg, wa, wb, inward, corners):
    """Lines only shade what lies straight ahead of them. Around a sharp outer corner, like the foot of a
    leaning pipe, that leaves a gap between two neighbours, which gets a fan of its own.

    Returns the fans as segments without length, their directions, widths, the two lines beside them and
    whether they sit at the end of the second one."""
    m = corners.tail_a & ~corners.tail_b                # a runs into the corner, b leaves it
    a, b, same = corners.a[m], corners.b[m], (corners.far_a == corners.far_b)[m]
    turn = _dot(inward[a], inward[b])
    da, db = _norm(seg.b[a] - seg.a[a]), _norm(seg.b[b] - seg.a[b])
    m = (turn < 0.64) & (_dot(db, inward[a]) < -1e-6) & (_dot(s.fn[seg.near[a]], s.fn[seg.near[b]]) > 0.5)
    a, b, turn, da, db, same = a[m], b[m], turn[m], da[m], db[m], same[m]
    same &= seg.patch[a] == seg.patch[b]
    wide = ~same & (turn < -0.17)                       # there the corner entries cover the first 90 degrees
    own = np.r_[a[same], a[wide], b[wide]]
    if not len(own):
        return None
    dirn = _norm(np.concatenate([(inward[a] + inward[b] + (da - db) * 0.1)[same], (inward[a] - db)[wide],
                                 (inward[b] + da)[wide]]))
    first = np.arange(len(own)) < same.sum() + wide.sum()       # taken from the end of a or the start of b
    f = first[:, None]
    p, n, o = (np.where(f, v[own], u[own]) for u, v in ((seg.a, seg.b), (seg.na, seg.nb), (seg.oa, seg.ob)))
    kw = {k: getattr(seg, k)[own] for k in Segments.FIELDS}
    none = np.full(len(own), -1)
    k = np.where(first, seg.kb[own], seg.ka[own])
    kw.update(a=p, b=p.copy(), na=n, nb=n.copy(), oa=o, ob=o.copy(), ka=k, kb=k.copy(), ga=k * 0.0, gb=k * 0.0,
              va=none, vb=none, vc=none, vd=none, kind=np.full(len(own), FILL))
    w = np.where(first, wb[own], wa[own])
    return Segments(**kw), dirn, w, np.r_[b[same], b[wide], a[wide]], own, first


def _corner_entries(s, seg, patch, sides, turns, line, links, h, f, shaded, width):
    """The lines leaving the corners of a face that don't belong to it: (segment, face, home, plane, strength). home
    is the side of the corner the face belongs to. The entry is strongest at the plane of another face, that is where
    the surface next to the segment ends, and as strong as the band on that surface is there."""
    a, b, pierce, home, corner = links
    order = np.argsort(h, kind='stable')
    count = np.bincount(h, minlength=len(seg))
    own, k = _expand(count[a])
    f = f[order][(np.cumsum(count) - count)[a[own]] + k]
    g, x, home, corner = b[own], pierce[own], home[own], corner[own]
    m = np.ones(len(g), bool)
    for face, surface in ((seg.near[g], patch[seg.near[g]]), (seg.far[g], seg.patch[g])):
        k = np.flatnonzero(patch[f] == surface)         # the same surface is fine if it is another side of the corner
        key = face[k] * s.nf + f[k]
        i = np.minimum(np.searchsorted(shaded, key), len(shaded) - 1)
        m[k] = (patch[f[k]] == sides.surface[home[k]]) & (shaded[i] != key)
    m[m] = _near_box(s, seg, width, g[m], f[m])
    g, f, x, home, corner = g[m], f[m], x[m], home[m], corner[m]
    face, arrives = turns.of(corner, line[g])
    m = arrives > 0.02
    g, f, x, home, corner, face, arrives = (y[m] for y in (g, f, x, home, corner, face, arrives))
    order = np.lexsort((-arrives, ~x, g * s.nf + f))
    g, f, home, corner, face, arrives = (y[order] for y in (g, f, home, corner, face, arrives))
    m = np.r_[True, (g[1:] != g[:-1]) | (f[1:] != f[:-1])] if len(g) else np.zeros(0, bool)
    g, f, home, corner, face, arrives = (y[m] for y in (g, f, home, corner, face, arrives))
    k = np.flatnonzero(patch[f] != sides.surface[home])                 # beyond the other edge of a narrow face
    home[k] = sides.on(corner[k], patch[f[k]])
    return g, f, home, face, arrives


def _name_rows(s, seg, line, corners, g, f):
    """The surface on the far side of every entry (line g on face f). Where a surface comes back to a corner from
    somewhere else, the lines there have something else behind them each, and both have to be felt. So it gets
    several names on the faces concerned. line is the uncut line every segment comes from."""
    name = seg.patch[g].copy()
    a, b, u, v = corners.a, corners.b, corners.far_a, corners.far_b
    m = (seg.patch[a] == seg.patch[b]) & (a < b) & (u >= 0) & (v >= 0)
    a, b, apart = line[a[m]], line[b[m]], (u != v)[m]
    n = int(line.max()) + 1 if len(line) else 1
    foes = np.unique(np.minimum(a, b)[apart] * n + np.maximum(a, b)[apart])
    foes = foes[foes // n != foes % n]
    if not len(foes):
        return name
    friends = np.setdiff1d(np.minimum(a, b)[~apart] * n + np.maximum(a, b)[~apart], foes)
    rows, back = np.unique(line[g] * s.nf + f, return_inverse=True)
    back, who = back.ravel(), rows // s.nf
    count = np.bincount(who, minlength=n)
    first = np.cumsum(count) - count

    def together(pairs):                                # both lines on the same face
        a, b = pairs // n, pairs % n
        own, k = _expand(count[a])
        i = first[a][own] + k
        key = b[own] * s.nf + rows[i] % s.nf
        j = np.minimum(np.searchsorted(rows, key), len(rows) - 1)
        m = rows[j] == key
        return i[m], j[m]
    i, j = together(foes)
    group = _components(len(rows), *together(friends))
    i, j = group[i], group[j]
    m = i != j
    lo, hi = np.minimum(i, j)[m], np.maximum(i, j)[m]
    order = np.argsort(lo, kind='stable')
    lo, hi = lo[order], hi[order]
    rank = np.zeros(len(rows), np.int64)
    for _ in range(4):
        np.maximum.at(rank, hi, rank[lo] + 1)
    rank = np.minimum(rank[group][back], 7)
    k = np.flatnonzero(rank)
    if len(k):
        _, new = np.unique(name[k] * 8 + rank[k], return_inverse=True)
        name[k] = int(max(seg.patch.max(), s.nf)) + 1 + new.ravel()
    return name


# ------------------------------------------------------------------------------------------------
# short lists for the shader

class Cells:
    """Splits busy faces until every cell needs at most SLOTS entries."""

    def __init__(self, s, seg, wa, wb, aim, na, nb, bend, eg, ef, name, ring, rec):
        self.s, self.seg, self.wa, self.wb, self.aim, self.bend = s, seg, wa, wb, aim, bend
        self.sides = int(name.max()) + 2 if len(name) else 1
        self.scale = float(seg.w.max())
        # the bounds are rough anyway, single precision is plenty and twice as fast
        e = seg.b - seg.a
        self.quick = [x.astype(np.float32) for x in (
            seg.a, e, 1.0 / np.maximum(_dot(e, e), 1e-30), np.minimum(wa, wb), np.maximum(wa, wb), bend,
            (na + nb) * 0.5, aim, np.sqrt(np.maximum(_dot(na, na), _dot(nb, nb))))]
        nf = s.nf
        self.head = np.zeros((nf, 3, 4))
        self.lists = [np.zeros((1, SLOTS), np.int64)]   # list 0: nothing to do
        self.grid = [np.zeros(1, np.int64)]
        self.nlist = self.ngrid = 1
        self.lost = 0
        if not len(eg):
            return
        order = np.lexsort((eg, ef))
        self.eg, self.ring, self.rec, self.name = eg[order], ring[order], rec[order], name[order]
        ef = ef[order]
        count = np.bincount(ef, minlength=nf)
        first = np.cumsum(count) - count
        few = np.flatnonzero((count > 0) & (count <= SLOTS))
        c, k = _expand(count[few])
        base = self._emit(len(few), c, first[few][c] + k, np.zeros(len(c)))
        self.head[few, 2, :3] = np.stack([np.ones(len(few)), np.ones(len(few)), self._point(base)], 1)
        busy = np.flatnonzero(count > SLOTS)
        if len(busy):
            self._split(busy, first, count)

    def _point(self, ids):
        self.grid.append(ids)
        self.ngrid += len(ids)
        return np.arange(self.ngrid - len(ids), self.ngrid)

    def _emit(self, n, cell, entry, rank):
        """Write lists for n cells, neighbours with the same far side next to each other."""
        order = np.lexsort((rank, self.name[entry], cell))
        cell, val = cell[order], self.rec[entry][order] + 1
        count = np.bincount(cell, minlength=n)
        slot = np.arange(len(cell)) - (np.cumsum(count) - count)[cell]
        out = np.zeros((n, SLOTS), np.int64)
        out[cell, slot] = val
        self.lists.append(out)
        self.nlist += n
        return np.arange(self.nlist - n, self.nlist)

    def _split(self, faces, first, count):
        s, seg = self.s, self.seg
        # frame of every busy face: U along its longest edge
        e = s.co[s.lv[s.nx]] - s.co[s.lv]
        ll = _dot(e, e)
        top = np.maximum.reduceat(ll, s.ls)
        loop = np.flatnonzero(ll == top[s.lf])
        pick = np.zeros(s.nf, np.int64)
        pick[s.lf[loop]] = loop
        U = _norm(e[pick[faces]])
        N = s.fn[faces]
        V = _norm(np.cross(N, U))
        U = np.cross(V, N)
        slot = np.full(s.nf, -1)
        slot[faces] = np.arange(len(faces))
        lp = np.flatnonzero(slot[s.lf] >= 0)
        o = slot[s.lf[lp]]
        p = s.co[s.lv[lp]]
        start = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
        pu, pv, pn = _dot(p, U[o]), _dot(p, V[o]), _dot(p, N[o])
        u0, v0 = np.minimum.reduceat(pu, start), np.minimum.reduceat(pv, start)
        du = np.maximum(np.maximum.reduceat(pu, start) - u0, 1e-9)
        dv = np.maximum(np.maximum.reduceat(pv, start) - v0, 1e-9)
        h0 = np.add.reduceat(pn, start) / np.diff(np.r_[start, len(o)])
        nx0 = np.clip(np.round(du / dv), 1, 32).astype(np.int64)

        cf, ci = _expand(nx0)
        cj = np.zeros(len(cf), np.int64)
        # every entry only goes into the columns its band can reach
        o, k = _expand(count[faces])
        entry = first[faces[o]] + k
        g = self.eg[entry]
        a, b, w = _dot(seg.a[g], U[o]) - u0[o], _dot(seg.b[g], U[o]) - u0[o], np.maximum(self.wa[g], self.wb[g])
        n = nx0[o]
        lo = np.clip(np.floor((np.minimum(a, b) - w) / du[o] * n), 0, n - 1).astype(np.int64)
        hi = np.clip(np.floor((np.maximum(a, b) + w) / du[o] * n), 0, n - 1).astype(np.int64)
        i, k = _expand(hi - lo + 1)
        c, entry = (np.cumsum(nx0) - nx0)[o[i]] + lo[i] + k, entry[i]
        leaves = []
        level = 0
        while len(cf):
            n = 1 << level
            su, sv = du[cf] / (nx0[cf] * n), dv[cf] / n
            r = 0.5 * np.hypot(su, sv)
            mid = (U[cf] * (u0[cf] + (ci + 0.5) * su)[:, None] + V[cf] * (v0[cf] + (cj + 0.5) * sv)[:, None]
                   + N[cf] * h0[cf][:, None])
            keep, gain = self._relevant(mid[c], r[c], c, entry)
            c, entry, gain = c[keep], entry[keep], gain[keep]
            cnt = np.bincount(c, minlength=len(cf))
            stop = cnt <= SLOTS
            if not stop.all():                          # what would the others lose without the least important?
                k = np.flatnonzero(~stop[c])
                k = k[np.lexsort((-gain[k], c[k]))]
                size = cnt[~stop]
                head = np.cumsum(size) - size
                allowed = 0.03 * np.maximum(0.1 * self.scale / r[~stop], 1.0) ** 2      # small spots may be rougher
                stop[~stop] = ((gain[k[head + SLOTS]] < allowed) | (r[~stop] < 0.03 * self.scale)
                               | (nx0[cf[~stop]] * n * n >= MAX_CELLS * MAX_CELLS))
                k = k[(np.arange(len(k)) - np.repeat(head, size) >= SLOTS) & stop[c[k]]]
                self.lost += int((gain[k] >= 0.03).sum())
                keep = np.ones(len(c), bool)
                keep[k] = False
                c, entry, gain = c[keep], entry[keep], gain[keep]
            new = np.cumsum(stop) - 1
            m = stop[c]
            ids = self._emit(int(stop.sum()), new[c[m]], entry[m], -gain[m]) if stop.any() else np.zeros(0, np.int64)
            leaves.append((cf[stop], np.full(int(stop.sum()), level), ci[stop], cj[stop], ids))
            # four children for the rest
            go = np.flatnonzero(~stop)
            back = np.full(len(cf), -1)
            back[go] = np.arange(len(go))
            m = ~stop[c]
            cc, ce = back[c[m]], entry[m]
            q = np.arange(4)
            cf, ci, cj = (np.repeat(cf[go], 4), (ci[go][:, None] * 2 + (q & 1)).ravel(),
                          (cj[go][:, None] * 2 + (q >> 1)).ravel())
            c = (cc[:, None] * 4 + q).ravel()
            entry = np.repeat(ce, 4)
            level += 1

        cf, lv, ci, cj, ids = (np.concatenate(x) for x in zip(*leaves))
        deep = np.zeros(len(faces), np.int64)
        np.maximum.at(deep, cf, lv)
        ny = 1 << deep
        nx = nx0 * ny
        base = np.cumsum(nx * ny) - nx * ny
        flat = np.zeros(int((nx * ny).sum()), np.int64)
        b = 1 << (deep[cf] - lv)
        o, k = _expand(b * b)
        x, y = ci[o] * b[o] + k % b[o], cj[o] * b[o] + k // b[o]
        flat[base[cf[o]] + y * nx[cf[o]] + x] = ids[o]
        self.grid.append(flat)
        base = base + self.ngrid
        self.ngrid += len(flat)
        su, sv = du / nx, dv / ny
        self.head[faces, 0] = np.c_[U / su[:, None], -u0 / su]
        self.head[faces, 1] = np.c_[V / sv[:, None], -v0 / sv]
        self.head[faces, 2, :3] = np.stack([nx, ny, base], 1)

    def _relevant(self, mid, r, cell, entry):
        """Which entries can still matter somewhere in a cell of radius r around mid. The offset to the
        nearest point of a line never changes by more than r inside the cell, that gives safe bounds."""
        A, E, ee, lo, hi, bend, side, aim, power = self.quick
        g, ring = self.eg[entry], self.ring[entry]
        r = r.astype(np.float32)
        q = mid.astype(np.float32) - A[g]
        e = E[g]
        t = np.clip(_dot(q, e) * ee[g], 0, 1)
        q -= e * t[:, None]
        d = np.maximum(np.sqrt(_dot(q, q)), 1e-12)
        row = self.rec[entry]
        x = _dot(q, aim[row])
        lo, hi, bend = lo[g], hi[g], bend[g]
        # lines fade with the direction, corners with the distance from the surface beside them
        ca, sr = np.clip(x / d, -1, 1), np.minimum(r / d, 1.0)
        cr = np.sqrt(1 - sr * sr)
        cc, ss = ca * cr, np.sqrt(1 - ca * ca) * sr
        own, x = ring == 0, np.abs(x) / np.maximum(ring, 1e-3)
        best = np.clip(1.0 - np.maximum(d - r, 0) / hi, 0, 1) * np.where(
            own, np.where((d <= r) | (ca >= cr), 1.0, np.clip(cc + ss, 0, 1)),
            ring * np.clip(1.0 - np.maximum(x - r, 0) * ring / hi, 0, 1))
        worst = np.clip(1.0 - (d + r) / lo, 0, 1) * np.where(
            own, np.clip(cc - ss, 0, 1) * (d > r),
            ring * np.clip(1.0 - (x + r) / np.maximum(lo * ring + (d - r) * (1.0 - ring), 1e-9), 0, 1))
        best, worst = best / (1.0 + (1.0 - best) * bend), worst / (1.0 + (1.0 - worst) * bend)
        # of all pieces with the same far side only the strongest one counts, the others are worth what they
        # could add to it somewhere in the cell
        key = cell * self.sides + self.name[entry]
        order = np.argsort(key, kind='stable')
        ks = key[order]
        start = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        size = np.diff(np.r_[start, len(ks)])
        score = (worst * 4.0 + best)[order]             # the leader: surely strong everywhere in the cell
        top = np.repeat(np.maximum.reduceat(score, start), size)
        first = np.flatnonzero(score == top)
        first = first[np.r_[True, ks[first[1:]] != ks[first[:-1]]]]
        lead = np.empty(len(key), np.int64)
        lead[order] = np.repeat(order[first], size)
        share = np.clip(best / np.maximum(worst[lead], 1e-9), 0, 1) ** BLEND
        d = side[row] - side[row[lead]]
        gain = np.maximum(best - worst[lead], 0) * power[row] + best[lead] * np.sqrt(_dot(d, d)) * share / (1.0 + share)
        gain = np.where(lead == np.arange(len(key)), best * power[row],
                        np.minimum(gain, best * np.maximum(power[row], 1)))
        return gain > 0.006, gain


# ------------------------------------------------------------------------------------------------

class Result:
    """What the shader needs for one object, and the lines to draw in the viewport (in object space)."""

    __slots__ = ('segs', 'lists', 'grid', 'head', 'S', 'nf', 'lines', 'widths', 'kinds', 'lost')


def _hand_out(s, rec, lists, grid, head, lines, near, widths, kinds, lost):
    """One result per object of s, each in the space of that object."""
    out = []
    for k, (R, t, S, Si, f0, f1) in enumerate(s.frames if s.part is not None else [(None, 0, s.S, s.Si, 0, s.nf)]):
        r = Result()
        r.S, r.nf, r.lost = S, f1 - f0, lost if k == 0 else 0
        r.head, r.grid, r.lists, r.segs = head, grid, lists, rec
        r.lines, r.widths, r.kinds = lines, widths, kinds
        if R is not None:
            r.head = head[f0:f1].copy()
            base = r.head[:, 2, 2].astype(np.int64)
            size = np.where(base > 0, r.head[:, 2, 0] * r.head[:, 2, 1], 0).astype(np.int64)
            own, i = _expand(size)
            cells = grid[base[own] + i]
            used = np.unique(np.r_[0, cells])           # number 0 stays 'nothing'
            r.grid, r.lists = np.r_[0, np.searchsorted(used, cells)], lists[used]
            used = np.unique(np.r_[0, r.lists.ravel()])
            r.lists, r.segs = np.searchsorted(used, r.lists), rec[used[1:] - 1]
            r.head[:, 2, 2] = np.where(base > 0, 1 + np.cumsum(size) - size, 0)
            r.head[:, :2, 3] += r.head[:, :2, :3] @ t
            r.head[:, :2, :3] = r.head[:, :2, :3] @ R
            r.segs[:, 0, :3] -= t
            r.segs[:, :, :3] = r.segs[:, :, :3] @ R
            r.segs[:, 2:4, :3] = r.segs[:, 2:4, :3] @ Si
            m = s.part[near] == k
            r.lines, r.widths, r.kinds = (lines[m] - t) @ R, widths[m], kinds[m]
        r.lines = (r.lines @ Si).astype(np.float32)
        r.head, r.segs = r.head.astype(np.float32), r.segs.astype(np.float32)
        r.widths, r.kinds = r.widths.astype(np.float32), r.kinds.astype(np.int8)
        out.append(r)
    return out


def solve(s, topo, default, cos_limit, cross_width):
    """The tables of every object in s. cross_width(groups) gives the width of crossing lines per group."""
    topo.set_gap(s, cross_width)
    i, j = topo.i, topo.j
    ex = s.width[s.le[i]].astype(np.float64)
    ex = np.where(ex != 0, ex, s.width[s.le[j]])
    width = _pick_width(ex, topo.sharp < cos_limit, default)
    bev = topo.hard & (width > 0)
    flow = ~bev & (~topo.hard | (topo.cos > COS_FLOW))

    (k, t0, t1, v0, v1, k0, k1), lined = topo.edges(s)
    patch = _components(s.nf, np.r_[s.lf[i[flow]], lined[0]], np.r_[s.lf[j[flow]], lined[1]])
    parts = []
    e = s.co[s.lv[s.nx[i[k]]]] - s.co[s.lv[i[k]]]
    m = bev[k] & (np.sqrt(_dot(e, e)) * (t1 - t0) > TINY)
    if m.any():
        k, t0, t1, v0, v1, k0, k1 = (c[m] for c in (k, t0, t1, v0, v1, k0, k1))
        a, b = s.co[s.lv[i[k]]], s.co[s.lv[s.nx[i[k]]]]
        t0, t1, n = t0[:, None], t1[:, None], len(k)
        na, oa = topo.na[k], s.cn[i[k]]
        dn, do = topo.nb[k] - na, s.cn[s.nx[i[k]]] - oa
        parts.append(Segments(a=a + (b - a) * t0, b=a + (b - a) * t1, na=_norm(na + dn * t0), nb=_norm(na + dn * t1),
                              oa=_norm(oa + do * t0), ob=_norm(oa + do * t1), ka=k0, kb=k1, ga=np.zeros(n),
                              gb=np.zeros(n), w=width[k], near=s.lf[i[k]], far=s.lf[j[k]], patch=patch[s.lf[j[k]]],
                              va=v0, vb=v1, vc=np.full(n, -1), vd=np.full(n, -1), kind=np.full(n, EDGE)))
    if len(topo.open):
        flat = s.flat[s.le[topo.open]] | (topo.shared[topo.open] < cos_limit)
        flat = _flat_segments(s, topo, flat, default, s.nf)
        if flat is not None:
            if parts:
                _carry_on(flat, parts[0], patch)
            parts.append(flat)
    cross = topo.cross
    if cross is not None:
        cross = _cross_segments(s, cross, _seam_widths(s, topo, cross_width, patch), patch)
    if cross is not None:
        parts.append(cross)

    if not parts:
        none = np.zeros(0, np.int64)
        return _hand_out(s, np.zeros((0, 5, 4)), np.zeros((1, SLOTS), np.int64), np.zeros(1, np.int64),
                         np.zeros((s.nf, 3, 4)), np.zeros((0, 2, 3)), none, none, none, 0)
    whole = Segments.join(parts)
    asked = whole.w.copy()
    _tame(s, whole, patch)
    inward = _inward(s, whole)
    home = patch[whole.near]
    h, f = _spread(s, whole, i[flow], j[flow], whole.w * 2.0, np.arange(len(whole)), whole.near)
    m = _right_side(s, whole, inward, h, f)
    h, f = h[m], f[m]
    a, b, _, gap, _ = _opposite(s, whole, h, f, inward[h], inward)
    sides = _Sides(s, topo.weld, whole, patch, i[flow], j[flow])
    corners = _Corners(whole, sides)
    apart = _three_sides(whole, home, corners)
    turns = _Turns(whole, corners, inward)
    m = _merging(whole, inward, apart, a, b, gap) > 0
    a, b = a[m], b[m]
    line, beyond, ahead, aim, own2, f2 = _echoes(s, whole, patch, inward, a, b, *_spread(
        s, whole, i[flow], j[flow], whole.w * 2.0, a, whole.far[b]))
    crowd = _Crowd(whole, sides, turns)
    part, t0, t1, wa, wb, even, root, ends = _even_corners(whole, sides, crowd, *_fit_to_faces(
        s, whole, apart, np.r_[h, line[own2]], np.r_[f, f2], np.concatenate([inward[h], ahead[own2]]), inward))
    seg, inward, uncut, base = _cut_pieces(whole, part, t0, t1), inward[part], part, part
    reach = np.maximum(wa, wb)
    # hand the faces of every line on to its pieces
    order = np.argsort(part, kind='stable')
    count = np.bincount(part, minlength=len(whole))
    own, k = _expand(count[h])
    h, f = order[(np.cumsum(count) - count)[h[own]] + k], f[own]
    shaded = np.unique(seg.near[h] * s.nf + f)          # which faces the lines of a face shade directly
    third = max(int(seg.patch.max()) + 1, s.nf)
    k, more = _knives(s, seg, patch, third)
    if more is not None:
        n = len(seg)
        seg, inward = Segments.join([seg, more]), np.concatenate([inward, inward[k]])
        wa, wb, reach = np.r_[wa, wa[k]], np.r_[wb, wb[k]], np.r_[reach, reach[k]]
        even, root = np.c_[even, np.ones((2, len(k)))], np.r_[root, root[k] + root.max() + 1]
        uncut, base = np.r_[uncut, len(whole) + np.arange(len(k))], np.r_[base, base[k]]
        copy = np.full(n, -1)
        copy[k] = n + np.arange(len(k))
        m = copy[h] >= 0
        h, f = np.r_[h, copy[h[m]]], np.r_[f, f[m]]
    if len(line):                                       # copies of the lines for the faces beyond the other edge
        n = len(seg)
        order = np.argsort(part, kind='stable')         # the pieces of every line
        count = np.bincount(part, minlength=len(whole))
        own, k = _expand(count[line])
        k = order[(np.cumsum(count) - count)[line[own]] + k]
        more = []
        for v in (seg.va[k], seg.vb[k]):
            there = sides.of(v, beyond[own])
            there = np.where(there < 0, sides.on(v, patch[beyond[own]]), there)
            more.append(crowd.factor(sides.of(v, sides.beyond(seg)[k]), there))
        even = np.c_[even, more]
        kw = {x: getattr(seg, x)[k] for x in Segments.FIELDS}
        kw.update({x: np.full(len(k), -1) for x in ('va', 'vb', 'vc', 'vd')})
        seg, inward = Segments.join([seg, Segments(**kw)]), np.concatenate([inward, aim[own]])
        wa, wb, reach = np.r_[wa, wa[k]], np.r_[wb, wb[k]], np.r_[reach, reach[k]]
        root = np.r_[root, np.arange(len(k)) + root.max() + 1]
        uncut, base = np.r_[uncut, uncut[k]], np.r_[base, base[k]]
        order = np.argsort(own, kind='stable')
        size = np.bincount(own, minlength=len(line))
        i2, k2 = _expand(size[own2])
        h = np.r_[h, n + order[(np.cumsum(size) - size)[own2[i2]] + k2]]
        f = np.r_[f, f2[i2]]
    corners = _Corners(seg, sides)
    links = _links(s, seg, corners, turns, base, ends, np.unique(root, return_inverse=True)[1].ravel())
    fans = _fillers(s, seg, wa, wb, inward, corners)
    if fans is not None:                                # they shade what the lines beside them shade
        fan, dirn, w, other, own, tail = fans
        n = len(seg)
        even, uncut = np.c_[even, np.tile(even[tail.astype(np.int64), own], (2, 1))], np.r_[uncut, uncut[own]]
        seg = Segments.join([seg, fan])
        inward, wa, wb, reach = np.concatenate([inward, dirn]), np.r_[wa, w], np.r_[wb, w], np.r_[reach, w]
        order = np.argsort(h, kind='stable')
        count = np.bincount(h, minlength=n)
        i2, k = _expand(count[np.r_[own, other]])
        k += (np.cumsum(count) - count)[np.r_[own, other]][i2]
        key = np.unique((n + i2 % len(own)) * s.nf + f[order[k]])
        h, f = np.r_[h, key // s.nf], np.r_[f, key % s.nf]
    reach = reach + np.maximum(np.abs(seg.ga), np.abs(seg.gb))
    m = _near_box(s, seg, reach, h, f)
    h, f = h[m], f[m]
    g2, f2, there, plane, arrives = _corner_entries(s, seg, patch, sides, turns, base, links, h, f, shaded, reach)
    n = len(seg)
    # corner entries need their own records
    key = (g2 * (sides.count + 1) + there + 1) * s.nf + plane
    _, first, idx = np.unique(key, return_index=True, return_inverse=True)
    corner_seg, there, plane, arrives = g2[first], there[first], plane[first], arrives[first]
    more = []
    for v in (seg.va[corner_seg], seg.vb[corner_seg]):
        at = np.where(there < 0, -1, np.where(sides.corner[there] == v, there, sides.on(v, sides.surface[there])))
        more.append(crowd.factor(sides.of(v, sides.beyond(seg)[corner_seg]), at))
    even = np.c_[even, more]
    # a hair behind the line, so that points right on it know which side they are on. Where parts float above each
    # other the band begins further back, at the line itself it is as strong as ever
    ga, gb = np.minimum(seg.ga, wa * 0.5), np.minimum(seg.gb, wb * 0.5)
    seg.a, seg.b = (p - inward * (seg.w * 5e-4 + g)[:, None] for p, g in ((seg.a, ga), (seg.b, gb)))
    ga, gb = np.maximum(ga, 0.0), np.maximum(gb, 0.0)
    seg.ka, seg.kb, wa, wb = seg.ka * (1.0 + ga / wa), seg.kb * (1.0 + gb / wb), wa + ga, wb + gb
    half = np.sqrt(np.clip((1.0 + _dot(_norm(seg.oa + seg.ob), _norm(seg.na + seg.nb))) * 0.5, 0, 1))
    bend = np.where(seg.patch < third, np.maximum(2.0 * half - 1.0, 0.0), 0.0)      # for an even tilt

    # one record for every line, direction and name of what lies behind it
    g, f = np.r_[h, g2], np.r_[f, f2]
    name = _name_rows(s, seg, uncut, corners, g, f)
    most = int(max(name.max(), 0)) + 1 if len(name) else 1
    key, row = np.unique(np.r_[h, n + idx.ravel()] * most + name, return_inverse=True)
    pick, name2, row = key // most, key % most, row.ravel()
    src, ring = np.r_[np.arange(n), corner_seg][pick], np.r_[np.zeros(n), arrives][pick]
    aim = np.concatenate([inward, s.fn[plane] * arrives[:, None]])[pick]
    even = (even[:, pick] * np.stack([seg.ka, seg.kb])[:, src])[:, :, None]                 # the strength
    na, nb = seg.na[src] * even[0], seg.nb[src] * even[1]
    cells = Cells(s, seg, wa, wb, aim, na, nb, bend, g, f, name, ring[row], row)
    rec = np.zeros((len(src), 5, 4))
    rec[:, 0, :3], rec[:, 0, 3] = seg.a[src], wa[src]
    rec[:, 1, :3], rec[:, 1, 3] = (seg.b - seg.a)[src], wb[src]
    # far normals as plain vectors in object space, the shader rotates their sum to world space
    rec[:, 2, :3], rec[:, 2, 3] = na @ s.Si, name2 + 1
    rec[:, 3, :3], rec[:, 3, 3] = nb @ s.Si, bend[src]
    rec[:, 4, :3], rec[:, 4, 3] = aim, ring
    once = np.flatnonzero((whole.kind == FLAT) | ((whole.kind == EDGE) & (whole.near < whole.far)))
    n2, n = int((whole.kind >= CROSS).sum()) // 2, len(whole)
    once = np.r_[once, np.arange(n - 2 * n2, n - n2)]
    # the viewport shows the widths that were set, not what fits
    return _hand_out(s, rec, np.concatenate(cells.lists), np.concatenate(cells.grid), cells.head,
                     np.stack([whole.a[once], whole.b[once]], 1), whole.near[once], asked[once],
                     np.minimum(whole.kind[once], CROSS), cells.lost)
