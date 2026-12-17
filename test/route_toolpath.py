#!/usr/bin/env python3
"""Route the moves between passes so the tool never leaves the surface outline.

Usage:
    python3 route_toolpath.py surface.ply tool_path.json -o tool_path_routed.json
    python3 route_toolpath.py surface.ply tool_path.json -o tool_path_routed.json --spacing 0.02

The planner returns passes, but not the moves between them. A straight move from
the end of one pass to the start of the next can cross outside the surface, for
example across a notch. This script:
  1. splits a pass wherever a link between two of its waypoints crosses outside
     the outline;
  2. replaces each move between consecutive passes with the shortest path that
     stays inside the outline, going around any obstacle;
  3. snaps every point back onto the mesh and gives it the orientation of the
     pass it leaves from.

Output: the same JSON layout as test_glb_plan.py --save, with the passes in
tool_paths (all in one ToolPaths / ToolPath, in order), and "transits": one
array of poses per move between consecutive passes.

The outline is the footprint of the mesh projected onto the XY plane. That is
exact for flat parts. For curved parts it checks the projection, and the points
are still snapped onto the mesh.

Requires: trimesh, numpy, shapely (pip install --user shapely).
"""

import argparse
import heapq
import json
import sys

import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
from trimesh.proximity import closest_point

# Tolerance for "inside": a small buffer around the outline absorbs float error.
TOL = 1e-4
CHECK_TOL = 1e-3


def footprint(mesh):
    """The mesh projected onto XY, as one polygon (buffered slightly to join neighbours)."""
    polys = []
    for tri in mesh.vertices[mesh.faces][:, :, :2]:
        p = Polygon(tri)
        if p.area > 1e-12:  # skip triangles seen edge-on
            polys.append(p)
    return unary_union(polys).buffer(TOL, quad_segs=1)


def link_inside(fp, a, b):
    return fp.covers(LineString([a[:2], b[:2]]))


def split_passes(fp, seg):
    """Split a pass wherever a link between two consecutive waypoints leaves the outline."""
    pieces = []
    current = [seg[0]]
    for a, b in zip(seg[:-1], seg[1:]):
        if link_inside(fp, a, b):
            current.append(b)
        else:
            pieces.append(np.array(current))
            current = [b]
    pieces.append(np.array(current))
    return pieces


def shortest_inside(fp, a, b):
    """Shortest 2D path from a to b that stays inside the footprint.

    Uses a visibility graph over the outline's corners. Returns a list of 2D points.
    """
    if fp.covers(LineString([a, b])):
        return [a, b]

    nodes = [a, b]
    geoms = fp.geoms if hasattr(fp, "geoms") else [fp]
    for g in geoms:
        nodes.extend(g.exterior.coords[:-1])
        for ring in g.interiors:
            nodes.extend(ring.coords[:-1])
    nodes = np.array(nodes)

    dist = {0: 0.0}
    prev = {}
    heap = [(0.0, 0)]
    done = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == 1:
            break
        for w in range(len(nodes)):
            if w in done or w == u:
                continue
            if not fp.covers(LineString([nodes[u], nodes[w]])):
                continue
            nd = d + np.linalg.norm(nodes[w] - nodes[u])
            if nd < dist.get(w, np.inf):
                dist[w] = nd
                prev[w] = u
                heapq.heappush(heap, (nd, w))

    if 1 not in prev:
        raise RuntimeError("No route inside the outline between two points. Check the mesh.")
    path = [1]
    while path[-1] != 0:
        path.append(prev[path[-1]])
    return [nodes[i] for i in reversed(path)]


def resample(xy, spacing):
    """Add points along each piece so consecutive points are at most `spacing` apart.

    The original corners are kept, so the route is not cut across a notch corner.
    """
    out = [xy[0]]
    for a, b in zip(xy[:-1], xy[1:]):
        length = np.linalg.norm(b - a)
        k = max(1, int(np.ceil(length / spacing)))
        for t in np.arange(1, k + 1) / k:
            out.append(a + t * (b - a))
    return np.array(out)


def snap_to_surface(mesh, xy, z_guess, quat):
    """Move points onto the closest point of the mesh and give them one orientation."""
    query = np.column_stack([xy, z_guess])
    closest, _, _ = closest_point(mesh, query)
    return np.column_stack([closest, np.tile(quat, (len(closest), 1))])


def main():
    parser = argparse.ArgumentParser(description="Route tool path moves so they stay on the surface outline.")
    parser.add_argument("mesh", help="the .ply file that was planned")
    parser.add_argument("toolpath", help="the JSON file written by test_glb_plan.py --save")
    parser.add_argument("-o", "--out", required=True, help="output JSON path")
    parser.add_argument("--spacing", type=float, default=0.02, help="max distance between routed points (m)")
    args = parser.parse_args()

    mesh = trimesh.load(args.mesh, force="mesh")
    fp = footprint(mesh)
    fp_check = fp.buffer(CHECK_TOL)

    with open(args.toolpath) as f:
        data = json.load(f)
    segments = [np.asarray(s, dtype=float) for tps in data["tool_paths"] for tp in tps for s in tp]
    if not segments:
        sys.exit("The JSON file has no segments.")

    passes = []
    for seg in segments:
        passes.extend(split_passes(fp, seg))
    n_split = len(passes) - len(segments)

    transits = []
    n_straight = n_routed = 0
    for a, b in zip(passes[:-1], passes[1:]):
        start, end = a[-1], b[0]
        path_xy = shortest_inside(fp, start[:2], end[:2])
        if len(path_xy) == 2:
            n_straight += 1
        else:
            n_routed += 1
        xy = resample(np.array(path_xy), args.spacing)
        z_guess = np.linspace(start[2], end[2], len(xy))
        transits.append(snap_to_surface(mesh, xy, z_guess, start[3:7]))

    # Check: every pass point and every routed point must be inside the outline.
    pass_pts = np.vstack([p[:, :3] for p in passes])
    transit_pts = np.vstack([t[:, :3] for t in transits]) if transits else np.zeros((0, 3))
    outside_passes = int((~shapely.contains_xy(fp_check, pass_pts[:, 0], pass_pts[:, 1])).sum())
    outside_transits = int((~shapely.contains_xy(fp_check, transit_pts[:, 0], transit_pts[:, 1])).sum())

    out = {
        "mesh_frame": data.get("mesh_frame", ""),
        "tool_paths": [[[p.tolist() for p in passes]]],
        "transits": [t.tolist() for t in transits],
    }
    with open(args.out, "w") as f:
        json.dump(out, f)

    print(f"Passes: {len(passes)} ({n_split} extra from splitting passes at the outline).")
    print(f"Moves between passes: {len(transits)} ({n_straight} already inside, {n_routed} routed around the outline).")
    print(f"Points outside the outline: passes {outside_passes}, moves {outside_transits}.")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
