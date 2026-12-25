# SPDX-License-Identifier: GPL-3.0-or-later
# Simple Bevel - (c) 2026 Iurii Kruglov & Claude
"""Packs the tables of all objects into one image."""

import numpy as np

from . import nodes

ROOM = 256                  # faces are handed out in steps, so small edits don't move other objects


def layout(results):
    """First face number of every object; number 0 means 'no bevel here'."""
    first, at = [], 1
    for r in results:
        first.append(at)
        at += -(-(len(r.head) + 1) // ROOM) * ROOM
    return first, at


def pack(results):
    first, nfaces = layout(results)
    n = len(results)
    objects = np.zeros((max(n, 1), 3, 4), np.float32)
    faces = np.zeros((nfaces, 3, 4), np.float32)
    grid, lists, segs = [np.zeros(1)], [np.zeros((1, nodes.SLOTS))], [np.zeros((1, 5, 4), np.float32)]
    ng = nl = ns = 1
    for k, r in enumerate(results):
        objects[k, :3, :3] = r.S
        head = r.head.copy()
        used = head[:, 2, 2] > 0
        head[used, 2, 2] += ng - 1
        head[:, :2] /= nodes.UNIT
        head[:, 2, 2] /= nodes.UNIT
        faces[first[k]:first[k] + len(head)] = head
        g = r.grid[1:].astype(np.float64)
        grid.append(np.where(g > 0, g + nl - 1, 0))
        l = r.lists[1:]
        lists.append(np.where(l > 0, l + ns - 1, 0))
        rec = r.segs.copy()
        rec[:, 1, 3] -= rec[:, 0, 3]                    # the shader wants differences
        rec[:, 3, :3] -= rec[:, 2, :3]
        segs.append(rec)
        ng += len(g)
        nl += len(l)
        ns += len(rec)
    grid, lists, segs = np.concatenate(grid) / nodes.UNIT, np.concatenate(lists) / nodes.UNIT, np.concatenate(segs)
    g4 = np.zeros((len(grid), 1, 4), np.float32)
    g4[:, 0, 0] = grid
    data = dict(objects=objects, faces=faces, grid=g4, segments=segs,
                lists=lists.reshape(-1, nodes.SLOTS // 4, 4).astype(np.float32))

    rows, at = {}, 0
    for name, stride in nodes.REGIONS:
        per_row = nodes.WIDTH // stride
        rows[name] = at
        at += -(-len(data[name]) // per_row)
    height = -(-at // 16) * 16
    out = np.zeros((height, nodes.WIDTH, 4), np.float32)
    for name, stride in nodes.REGIONS:
        per_row = nodes.WIDTH // stride
        d = data[name]
        full = -(-len(d) // per_row)
        block = np.zeros((full * per_row, stride, 4), np.float32)
        block[:len(d)] = d
        out[rows[name]:rows[name] + full, :per_row * stride] = block.reshape(full, per_row * stride, 4)
    return first, rows, height, out


def upload(results, soft=0.5):
    """Write everything into the data image and tell the shader where to find it."""
    import bpy
    first, rows, height, px = pack(results)
    img = nodes.data_image()
    if tuple(img.size) != (nodes.WIDTH, height):
        img.scale(nodes.WIDTH, height)
    img.pixels.foreach_set(px.ravel())
    img.update()
    look = bpy.data.node_groups[nodes.LOOKUP].nodes
    look['row'].outputs[0].default_value = 1.0 / height
    look['soft'].outputs[0].default_value = soft
    for name, row in rows.items():
        look[name].outputs[0].default_value = (row + 0.5) / height
    return first
