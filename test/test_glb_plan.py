#!/usr/bin/env python3
"""Send one exported PLY surface to the running plan_tool_path service.

Start the server first, in another terminal:
    ros2 run noether_ros noether_ros_tool_path_planning_server

Then run:
    python3 test_glb_plan.py surface.ply --line-spacing 0.02 --point-spacing 0.01 --publish

The spacing values are in meters. Pick them relative to the part size: the
extents printed by glb_tools.py --export are a good guide.

With --publish the client stays running and publishes the result for RViz2:
    /tool_path_markers  visualization_msgs/MarkerArray
                        the mesh as triangles, plus one line strip per segment
    /tool_path_poses    geometry_msgs/PoseArray
                        every waypoint, to show tool orientation

Extra Python needs where this client runs: trimesh and numpy (pip install trimesh).
"""

import argparse
import json
import os

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Point, PoseArray
from visualization_msgs.msg import Marker, MarkerArray
from noether_ros.srv import PlanToolPath


# Above this many faces the mesh marker is skipped, so the message stays small.
MAX_MESH_FACES = 50_000

# Alternating colours (RGBA) for neighbouring segments, so the lines are easy to tell apart.
SEGMENT_COLOURS = [(1.0, 0.2, 0.2, 1.0), (0.2, 0.4, 1.0, 1.0)]


CONFIG_TEMPLATE = """
mesh_modifiers:
  - name: NormalsFromMeshFaces
tool_path_planner:
  name: Multi
  gui_plugin_name: CrossHatchPlaneSlicer
  planners:
    - name: PlaneSlicer
      direction_generator:
        name: PrincipalAxis
        rotation_offset: 1.571
      origin_generator:
        name: AABBCenter
      line_spacing: {line_spacing}
      point_spacing: {point_spacing}
      min_hole_size: {min_hole_size}
      search_radius: {search_radius}
      min_segment_size: {min_segment_size}
      bidirectional: true
    - name: PlaneSlicer
      direction_generator:
        name: PCARotated
        direction_generator:
          name: PrincipalAxis
          rotation_offset: 1.571
        rotation_offset: 1.571
      origin_generator:
        name: AABBCenter
      line_spacing: {line_spacing}
      point_spacing: {point_spacing}
      min_hole_size: {min_hole_size}
      search_radius: {search_radius}
      min_segment_size: {min_segment_size}
      bidirectional: true
tool_path_modifiers:
  - name: SnakeOrganization
"""


def mesh_triangle_points(ply_path):
    """Return the mesh as a flat list of Points, three per triangle, or None if too big.

    Each triangle becomes three consecutive Points, which is what a TRIANGLE_LIST marker expects.
    """
    import trimesh  # imported here so the rest of the script works without it

    mesh = trimesh.load(ply_path, force="mesh")
    if len(mesh.faces) > MAX_MESH_FACES:
        return None
    triangles = mesh.vertices[mesh.faces].reshape(-1, 3)  # shape (faces*3, 3)
    return [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in triangles]


def segment_points(segment):
    """The (x, y, z) positions of one segment's poses, as Points."""
    return [Point(x=p.position.x, y=p.position.y, z=p.position.z) for p in segment.poses]


def build_marker_array(response, frame, mesh_points):
    """Turn a successful PlanToolPath response into markers for RViz."""
    markers = MarkerArray()

    if mesh_points is not None:
        mesh = Marker()
        mesh.header.frame_id = frame
        mesh.ns = "mesh"
        mesh.id = 0
        mesh.type = Marker.TRIANGLE_LIST
        mesh.action = Marker.ADD
        mesh.scale.x = 1.0
        mesh.scale.y = 1.0
        mesh.scale.z = 1.0
        mesh.color.r, mesh.color.g, mesh.color.b, mesh.color.a = 0.7, 0.7, 0.7, 0.6
        mesh.points = mesh_points
        markers.markers.append(mesh)

    marker_id = 1
    segment_index = 0
    for tool_paths in response.tool_paths:
        for tool_path in tool_paths.tool_paths:
            for segment in tool_path.segments:
                if len(segment.poses) < 2:
                    continue  # a single point cannot be drawn as a line
                line = Marker()
                line.header.frame_id = frame
                line.ns = "tool_path"
                line.id = marker_id
                line.type = Marker.LINE_STRIP
                line.action = Marker.ADD
                line.scale.x = 0.004  # line width in metres
                r, g, b, a = SEGMENT_COLOURS[segment_index % len(SEGMENT_COLOURS)]
                line.color.r, line.color.g, line.color.b, line.color.a = r, g, b, a
                line.points = segment_points(segment)
                markers.markers.append(line)
                marker_id += 1
                segment_index += 1

    return markers


def build_pose_array(response, frame):
    """All waypoints from the response, flattened into one PoseArray."""
    pose_array = PoseArray()
    pose_array.header.frame_id = frame
    for tool_paths in response.tool_paths:
        for tool_path in tool_paths.tool_paths:
            for segment in tool_path.segments:
                pose_array.poses.extend(segment.poses)
    return pose_array


def save_result(response, frame, path):
    """Write the tool path to JSON, keeping the same nesting as the response.

    Layout: tool_paths[ToolPaths][ToolPath][segment] = list of poses, each pose
    as [x, y, z, qx, qy, qz, qw].
    """
    data = {
        "mesh_frame": frame,
        "tool_paths": [
            [
                [
                    [
                        [p.position.x, p.position.y, p.position.z,
                         p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
                        for p in segment.poses
                    ]
                    for segment in tool_path.segments
                ]
                for tool_path in tool_paths.tool_paths
            ]
            for tool_paths in response.tool_paths
        ],
    }
    with open(path, "w") as f:
        json.dump(data, f)
    print(f"Saved tool path to {path}")


def print_rviz_instructions():
    print(
        "\nTo view in RViz2 (in another terminal, same ROS setup):\n"
        "  rviz2\n"
        "  Global Options > Fixed Frame: world  (the --mesh-frame value)\n"
        "  Add > By topic > /tool_path_markers > MarkerArray\n"
        "  Add > By topic > /tool_path_poses   > PoseArray\n"
        "Press Ctrl-C here to stop publishing.\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Plan a tool path on one PLY surface.")
    parser.add_argument("mesh", help="path to the .ply file (absolute paths are safest)")
    parser.add_argument("--mesh-frame", default="world", help="TF frame the mesh is expressed in")
    parser.add_argument("--line-spacing", type=float, default=0.05, help="distance between raster lines (m)")
    parser.add_argument("--point-spacing", type=float, default=0.01, help="distance between poses on a line (m)")
    parser.add_argument("--min-hole-size", type=float, default=0.05, help="smaller gaps are bridged (m)")
    parser.add_argument("--search-radius", type=float, default=0.05, help="neighbourhood for normals (m)")
    parser.add_argument("--min-segment-size", type=float, default=0.05, help="shorter segments are dropped (m)")
    parser.add_argument("--publish", action="store_true", help="publish the result to RViz topics and keep running")
    parser.add_argument("--save", metavar="PATH.json", help="save the tool path to a JSON file for view_toolpath.py")
    args = parser.parse_args()

    mesh_path = os.path.abspath(args.mesh)
    if not os.path.isfile(mesh_path):
        parser.error(f"mesh not found: {mesh_path}")

    config = CONFIG_TEMPLATE.format(
        line_spacing=args.line_spacing,
        point_spacing=args.point_spacing,
        min_hole_size=args.min_hole_size,
        search_radius=args.search_radius,
        min_segment_size=args.min_segment_size,
    )

    rclpy.init()
    node = Node("glb_plan_client")
    client = node.create_client(PlanToolPath, "plan_tool_path")
    if not client.wait_for_service(timeout_sec=5.0):
        node.destroy_node()
        rclpy.shutdown()
        raise SystemExit("plan_tool_path service not found. Is the server running?")

    request = PlanToolPath.Request()
    request.config = config
    request.mesh_file = mesh_path
    request.mesh_frame = args.mesh_frame

    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future)
    response = future.result()

    if response is None:
        print("No response received")
    elif not response.success:
        print("Planning failed:\n" + response.message)
    else:
        paths = response.tool_paths
        total_segments = sum(len(tool_path.segments) for tps in paths for tool_path in tps.tool_paths)
        total_poses = sum(len(seg.poses) for tps in paths for tool_path in tps.tool_paths for seg in tool_path.segments)
        print(f"Planned: {len(paths)} tool path set(s), {total_segments} segment(s), {total_poses} pose(s)")

        if args.save:
            save_result(response, args.mesh_frame, args.save)

        if args.publish:
            publish_result(node, response, args.mesh_frame, mesh_path)

    node.destroy_node()
    rclpy.shutdown()


def publish_result(node, response, frame, mesh_path):
    """Publish the planned result on transient-local topics and keep republishing until Ctrl-C."""
    qos = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    marker_pub = node.create_publisher(MarkerArray, "tool_path_markers", qos)
    pose_pub = node.create_publisher(PoseArray, "tool_path_poses", qos)

    mesh_points = mesh_triangle_points(mesh_path)
    if mesh_points is None:
        print(f"Mesh has more than {MAX_MESH_FACES} faces, so the mesh is not published. The path still is.")

    markers = build_marker_array(response, frame, mesh_points)
    poses = build_pose_array(response, frame)

    def republish():
        now = node.get_clock().now().to_msg()
        for m in markers.markers:
            m.header.stamp = now
        poses.header.stamp = now
        marker_pub.publish(markers)
        pose_pub.publish(poses)

    republish()
    print_rviz_instructions()
    node.create_timer(1.0, republish)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
