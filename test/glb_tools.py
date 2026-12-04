#!/usr/bin/env python3
"""List and export individual surfaces from a GLB scene as PLY files.

The noether_ros planning server loads meshes with PCL, which reads PLY/OBJ/STL
but not GLB. Use this script to pick one piece of a GLB scene and save it as
PLY, then pass that PLY path to the planning service.

Examples:
    # Show every triangle mesh in the scene with its index and size
    python3 glb_tools.py 303.glb --list

    # Export one piece (exact name, or a unique substring)
    python3 glb_tools.py 303.glb --export Tub_Floor --out tub_floor.ply

    # Reduce the face count of a very dense piece before exporting
    python3 glb_tools.py 303.glb --export Toilet_Bowl --out bowl.ply --decimate 20000

Requires: trimesh (and optionally fast_simplification for --decimate).
"""

import argparse
import sys

import numpy as np
import trimesh


def load_scene(path):
    scene = trimesh.load(path, force="scene")
    if not isinstance(scene, trimesh.Scene):
        raise SystemExit(f"{path} did not load as a scene")
    return scene


def mesh_geometries(scene):
    """Return {name: Trimesh} for triangle meshes only (point clouds are skipped)."""
    return {name: geom for name, geom in scene.geometry.items() if isinstance(geom, trimesh.Trimesh)}


def world_transform_for(scene, geometry_name):
    """Find the scene-graph transform that places this geometry in scene coordinates."""
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        if geom_name == geometry_name:
            return transform
    return np.eye(4)


def list_meshes(scene):
    meshes = mesh_geometries(scene)
    print(f"{'#':>3}  {'name':45s} {'faces':>7}  extents (m)")
    for i, (name, geom) in enumerate(meshes.items()):
        extents = [round(float(x), 3) for x in geom.extents]
        print(f"{i:>3}  {name:45s} {len(geom.faces):>7}  {extents}")
    skipped = len(scene.geometry) - len(meshes)
    print(f"\n{len(meshes)} triangle meshes, {skipped} non-mesh geometries skipped")


def find_geometry(meshes, query):
    """Exact match first, then a unique substring match. Exit with candidates if ambiguous."""
    if query in meshes:
        return query
    matches = [name for name in meshes if query.lower() in name.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        sys.exit(f"No mesh matches '{query}'. Run with --list to see names.")
    sys.exit("'" + query + "' matches several meshes:\n  " + "\n  ".join(matches))


def clean_mesh(geom):
    """Weld duplicate vertices, drop degenerate faces, and make winding consistent.

    GLB files often store a separate copy of each vertex per face group. Without welding,
    triangles that touch in space are not connected, and the planner can fail with
    "Connecting vertex does not exist at the start or end of a segment".
    """
    before_v, before_f = len(geom.vertices), len(geom.faces)
    geom.merge_vertices(digits_vertex=6)  # weld vertices within 1 micrometre
    geom.update_faces(geom.nondegenerate_faces())
    geom.remove_unreferenced_vertices()
    flipped = 0
    if not geom.is_winding_consistent:
        was = geom.faces.copy()
        trimesh.repair.fix_normals(geom)
        flipped = int((was != geom.faces).any(axis=1).sum())
    print(f"  cleaned: vertices {before_v} -> {len(geom.vertices)}, "
          f"faces {before_f} -> {len(geom.faces)}, faces re-oriented: {flipped}")
    return geom


def export_mesh(scene, name, out_path, decimate=None, clean=True):
    meshes = mesh_geometries(scene)
    key = find_geometry(meshes, name)
    geom = meshes[key].copy()

    # Place the piece where it sits in the scene, so its coordinates match the scene.
    geom.apply_transform(world_transform_for(scene, key))

    # Work on a fresh copy with no processing, so the vertices are exactly as stored.
    geom = trimesh.Trimesh(vertices=geom.vertices, faces=geom.faces, process=False)
    if clean:
        geom = clean_mesh(geom)

    if decimate and len(geom.faces) > decimate:
        try:
            geom = geom.simplify_quadric_decimation(face_count=decimate)
        except ImportError:
            sys.exit("--decimate needs the 'fast_simplification' package: pip install fast_simplification")

    # Keep only what PCL needs: geometry, no textures or materials.
    out = trimesh.Trimesh(vertices=geom.vertices, faces=geom.faces, process=False)
    out.export(out_path, file_type="ply")

    print(f"Exported '{key}' to {out_path}")
    print(f"  faces: {len(out.faces)}  vertices: {len(out.vertices)}")
    print(f"  extents (m): {[round(float(x), 3) for x in out.extents]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("glb", help="path to the .glb file")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="list triangle meshes in the scene")
    group.add_argument("--export", metavar="NAME", help="export one mesh by exact name or unique substring")
    parser.add_argument("--out", help="output .ply path (required with --export)")
    parser.add_argument("--decimate", type=int, metavar="N", help="reduce to about N faces before export")
    parser.add_argument("--no-clean", action="store_true",
                        help="export the raw geometry without welding or fixing winding")
    args = parser.parse_args()

    scene = load_scene(args.glb)

    if args.list:
        list_meshes(scene)
    else:
        if not args.out:
            parser.error("--export needs --out")
        export_mesh(scene, args.export, args.out, args.decimate)


if __name__ == "__main__":
    main()
