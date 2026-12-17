#!/usr/bin/env python3
"""View a planned tool path on its mesh. Runs on the host, no ROS needed.

Usage:
    python3 view_toolpath.py mesh.ply toolpath.json
    python3 view_toolpath.py mesh.ply toolpath.json --arrow-every 40
    python3 view_toolpath.py mesh.ply toolpath.json --screenshot out.png

    # Yellow marker travelling along the route, with a yellow trail
    python3 view_toolpath.py mesh.ply toolpath.json --animate
    python3 view_toolpath.py mesh.ply toolpath.json --animate --gif trace.gif
    python3 view_toolpath.py mesh.ply toolpath.json --animate --screenshot still.png --progress 0.5
    python3 view_toolpath.py mesh.ply toolpath.json --animate --show-glides
    python3 view_toolpath.py mesh.ply toolpath.json --mesh-alpha 0.9

    # Routed moves (from route_toolpath.py) are drawn on the surface
    python3 view_toolpath.py mesh.ply tool_path_routed.json --animate

toolpath.json is written by test_glb_plan.py --save.

Each red or blue line is one segment (a continuous raster pass). With
--arrow-every N, every Nth waypoint gets an arrow along the tool axis.

--animate walks the marker through every waypoint in order. The planner gives
separate segments with no transitions between them, so the marker glides in a
straight line from the end of one segment to the start of the next. The trail
shows only the waypoints already visited. --animate uses matplotlib.

Backend: pyvista if installed (interactive, rotate with the mouse), otherwise
matplotlib (always available here). Force one with --backend.

Requires: trimesh, numpy, scipy, and matplotlib or pyvista. GIF output needs Pillow.
"""

import argparse
import json
import sys

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

# Colours for alternating segments, as RGB in 0..1.
SEGMENT_COLOURS = [(0.9, 0.2, 0.2), (0.2, 0.4, 0.95)]

# Animation colours (RGB in 0..1).
MARKER_COLOUR = (1.0, 0.85, 0.0)
TRAIL_COLOUR = (1.0, 0.85, 0.0)

# matplotlib gets slow with huge meshes, so it draws a subset of faces above this.
MPL_MAX_FACES = 20_000

# Animation length: at most this many frames, and this many glide frames between segments.
ANIM_MAX_FRAMES = 400
GLIDE_STEPS = 5
ANIM_INTERVAL_MS = 30

# Mesh edge and glide colours (RGB in 0..1).
MESH_EDGE_COLOUR = (0.25, 0.25, 0.25)
GLIDE_COLOUR = (0.4, 0.4, 0.4)


def load_segments(json_path):
    """Return (mesh_frame, segments) where segments is a list of (N, 7) arrays.

    Each row is [x, y, z, qx, qy, qz, qw].
    """
    with open(json_path) as f:
        data = json.load(f)
    segments = []
    for tool_path_sets in data["tool_paths"]:
        for tool_paths in tool_path_sets:
            for segment in tool_paths:
                if len(segment) >= 1:
                    segments.append(np.asarray(segment, dtype=float))
    return data.get("mesh_frame", ""), segments


def load_transits(json_path):
    """Routed moves from route_toolpath.py, one (N, 7) array per move, or None if the file has none."""
    with open(json_path) as f:
        data = json.load(f)
    if "transits" not in data:
        return None
    return [np.asarray(t, dtype=float) for t in data["transits"]]


def tool_axes(poses):
    """Unit tool-axis vectors (the pose's local z) for an (N, 7) pose array."""
    rot = Rotation.from_quat(poses[:, 3:7])  # scipy expects [qx, qy, qz, qw]
    return rot.apply(np.tile([0.0, 0.0, 1.0], (len(poses), 1)))


def view_matplotlib(mesh, segments, arrow_every, screenshot, mesh_alpha):
    import matplotlib
    if screenshot:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")

    draw_mesh_mpl(ax, mesh, mesh_alpha)

    for i, seg in enumerate(segments):
        colour = SEGMENT_COLOURS[i % len(SEGMENT_COLOURS)]
        ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=colour, linewidth=1.5)
        if arrow_every > 0:
            picks = seg[::arrow_every]
            axes = tool_axes(picks)
            ax.quiver(picks[:, 0], picks[:, 1], picks[:, 2],
                      axes[:, 0], axes[:, 1], axes[:, 2],
                      length=0.02 * np.ptp(mesh.bounds), normalize=True,
                      color=colour, linewidth=0.8)

    # Equal scale on all three axes, so the part is not stretched.
    lo, hi = mesh.bounds
    centre = (lo + hi) / 2
    radius = (hi - lo).max() / 2
    ax.set_xlim(centre[0] - radius, centre[0] + radius)
    ax.set_ylim(centre[1] - radius, centre[1] + radius)
    ax.set_zlim(centre[2] - radius, centre[2] + radius)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(f"{len(segments)} segment(s), mesh {len(mesh.faces)} faces")

    if screenshot:
        fig.savefig(screenshot, dpi=120, bbox_inches="tight")
        print(f"Saved {screenshot}")
    else:
        plt.show()


def build_route(segments, transits=None):
    """Join all segments into one ordered route.

    Returns (points, is_waypoint, seg_id).
      points:      (M, 3) positions along the route.
      is_waypoint: True for planner waypoints, False for the straight glides between segments.
      seg_id:      the segment index for each waypoint, and -1 for each glide point.
    """
    points = []
    is_waypoint = []
    seg_id = []
    for i, seg in enumerate(segments):
        if i > 0:
            if transits is not None:
                # A routed move: its ends are the two passes, so only the points between them are added.
                for p in transits[i - 1][1:-1, :3]:
                    points.append(p)
                    is_waypoint.append(False)
                    seg_id.append(-1)
            else:
                start = points[-1]
                end = seg[0, :3]
                for t in np.linspace(0, 1, GLIDE_STEPS + 2)[1:-1]:
                    points.append(start + t * (end - start))
                    is_waypoint.append(False)
                    seg_id.append(-1)
        for p in seg[:, :3]:
            points.append(p)
            is_waypoint.append(True)
            seg_id.append(i)
    return np.array(points), np.array(is_waypoint), np.array(seg_id)


def trail_polyline(route, seg_id, visited):
    """Points for the trail, with a NaN row wherever the segment changes.

    matplotlib leaves a gap at a NaN row, so no straight chord is drawn from the end
    of one segment to the start of the next.
    """
    pts = route[visited]
    ids = seg_id[visited]
    breaks = np.flatnonzero(np.diff(ids) != 0) + 1
    return np.insert(pts, breaks, np.nan, axis=0)


def draw_mesh_mpl(ax, mesh, alpha):
    """Draw the mesh with visible triangle edges, so the boundary is easy to see."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    faces = mesh.faces
    if len(faces) > MPL_MAX_FACES:
        step = int(np.ceil(len(faces) / MPL_MAX_FACES))
        faces = faces[::step]
        print(f"Mesh has {len(mesh.faces)} faces; drawing every {step}th face in matplotlib.")
    ax.add_collection3d(Poly3DCollection(mesh.vertices[faces],
                                         facecolor=(0.75, 0.75, 0.75, alpha),
                                         edgecolor=(*MESH_EDGE_COLOUR, 0.5), linewidth=0.25))


def view_animate(mesh, segments, screenshot, gif_path, progress, mesh_alpha, show_glides, transits=None):
    import matplotlib
    if screenshot or gif_path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    route, is_wp, seg_id = build_route(segments, transits)
    wp_index = np.flatnonzero(is_wp)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")

    draw_mesh_mpl(ax, mesh, mesh_alpha)

    # The full route stays visible, faintly, under the animation.
    for i, seg in enumerate(segments):
        colour = SEGMENT_COLOURS[i % len(SEGMENT_COLOURS)]
        ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=colour, linewidth=1, alpha=0.35)
    if transits is not None:
        # Routed moves stay on the surface, so they are drawn by default.
        for t in transits:
            ax.plot(t[:, 0], t[:, 1], t[:, 2], color=GLIDE_COLOUR, linewidth=1, alpha=0.7)
    elif show_glides:
        # Straight jumps are not planner output, so they are hidden unless asked for.
        for a, b in zip(segments[:-1], segments[1:]):
            ax.plot([a[-1, 0], b[0, 0]], [a[-1, 1], b[0, 1]], [a[-1, 2], b[0, 2]],
                    color=GLIDE_COLOUR, linewidth=1, linestyle="--", alpha=0.6)

    # Thin enough that closely spaced passes do not merge into a solid sheet over the surface.
    trail, = ax.plot([], [], [], color=TRAIL_COLOUR, linewidth=1.0)
    marker, = ax.plot([], [], [], linestyle="none", marker="o", markersize=11,
                      markerfacecolor=MARKER_COLOUR, markeredgecolor="black", markeredgewidth=1)

    def draw(i):
        """Show the marker at route index i, with the trail of waypoints visited so far."""
        x, y, z = route[i]
        marker.set_data_3d([x], [y], [z])
        # Smaller and faded while gliding, so it is clear this is not a planned pass.
        marker.set_markersize(11 if is_wp[i] else 6)
        marker.set_alpha(1.0 if is_wp[i] else 0.5)
        visited = wp_index[: np.searchsorted(wp_index, i, side="right")]
        pts = trail_polyline(route, seg_id, visited)
        if len(pts):
            trail.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        else:
            trail.set_data_3d([], [], [])

    lo, hi = mesh.bounds
    centre = (lo + hi) / 2
    radius = (hi - lo).max() / 2
    ax.set_xlim(centre[0] - radius, centre[0] + radius)
    ax.set_ylim(centre[1] - radius, centre[1] + radius)
    ax.set_zlim(centre[2] - radius, centre[2] + radius)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(f"Yellow marker follows the tool path: {len(segments)} segment(s), {int(is_wp.sum())} waypoints")

    if screenshot:
        i = int(np.clip(progress, 0.0, 1.0) * (len(route) - 1))
        draw(i)
        fig.savefig(screenshot, dpi=120, bbox_inches="tight")
        print(f"Saved {screenshot} at {progress:.0%} of the route")
        return

    # Subsample so the animation has a reasonable number of frames.
    step = int(np.ceil(len(route) / ANIM_MAX_FRAMES))
    frame_index = np.arange(0, len(route), step)
    anim = FuncAnimation(fig, lambda k: draw(frame_index[k]), frames=len(frame_index),
                         interval=ANIM_INTERVAL_MS, repeat=True)

    if gif_path:
        try:
            anim.save(gif_path, writer=PillowWriter(fps=1000 // ANIM_INTERVAL_MS))
        except ImportError:
            sys.exit("Writing a GIF needs Pillow: pip install --user pillow")
        print(f"Saved {gif_path} ({len(frame_index)} frames)")
    else:
        plt.show()


def view_pyvista(mesh, segments, arrow_every, screenshot):
    import pyvista as pv

    pl = pv.Plotter(off_screen=bool(screenshot))
    faces = np.hstack([np.full((len(mesh.faces), 1), 3), mesh.faces]).ravel()
    pl.add_mesh(pv.PolyData(mesh.vertices, faces), color=(0.75, 0.75, 0.75), opacity=0.35)

    for i, seg in enumerate(segments):
        colour = SEGMENT_COLOURS[i % len(SEGMENT_COLOURS)]
        pl.add_lines(seg[:, :3], color=colour, width=2)
        if arrow_every > 0:
            picks = seg[::arrow_every]
            pl.add_arrows(picks[:, :3], tool_axes(picks), mag=0.02 * np.ptp(mesh.bounds), color=colour)

    pl.show_axes()
    pl.add_text(f"{len(segments)} segment(s)", font_size=10)
    if screenshot:
        pl.show(screenshot=screenshot)
        print(f"Saved {screenshot}")
    else:
        pl.show()


def main():
    parser = argparse.ArgumentParser(description="View a tool path on its mesh.")
    parser.add_argument("mesh", help="the .ply file that was planned")
    parser.add_argument("toolpath", help="the JSON file written by test_glb_plan.py --save")
    parser.add_argument("--arrow-every", type=int, default=0, metavar="N",
                        help="draw a tool-axis arrow every N waypoints (0 = none)")
    parser.add_argument("--screenshot", metavar="PNG", help="save an image instead of opening a window")
    parser.add_argument("--backend", choices=["auto", "pyvista", "matplotlib"], default="auto")
    parser.add_argument("--animate", action="store_true",
                        help="animate a yellow marker along the route, with a trail (uses matplotlib)")
    parser.add_argument("--gif", metavar="PATH.gif", help="with --animate, save the animation as a GIF")
    parser.add_argument("--progress", type=float, default=0.5, metavar="0-1",
                        help="with --animate --screenshot, how far along the route to draw (default 0.5)")
    parser.add_argument("--mesh-alpha", type=float, default=0.6, metavar="0-1",
                        help="how opaque the mesh is in matplotlib views (default 0.6)")
    parser.add_argument("--show-glides", action="store_true",
                        help="with --animate, draw the straight jumps between segments as dashed lines")
    args = parser.parse_args()

    mesh = trimesh.load(args.mesh, force="mesh")
    frame, segments = load_segments(args.toolpath)
    transits = load_transits(args.toolpath)
    if not segments:
        sys.exit("The JSON file has no segments to draw.")
    print(f"Mesh: {len(mesh.faces)} faces, frame '{frame}'. Tool path: {len(segments)} segment(s).")

    if args.animate:
        if args.backend == "pyvista":
            print("Note: --animate uses matplotlib, so --backend pyvista is ignored.")
        view_animate(mesh, segments, args.screenshot, args.gif, args.progress,
                     args.mesh_alpha, args.show_glides, transits)
        return

    backend = args.backend
    if backend == "auto":
        try:
            import pyvista  # noqa: F401
            backend = "pyvista"
        except ImportError:
            backend = "matplotlib"

    if backend == "pyvista":
        view_pyvista(mesh, segments, args.arrow_every, args.screenshot)
    else:
        view_matplotlib(mesh, segments, args.arrow_every, args.screenshot, args.mesh_alpha)


if __name__ == "__main__":
    main()
