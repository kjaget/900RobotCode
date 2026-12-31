#!/usr/bin/env python3
"""Plan paths from each 2025 coral station to each side of the reef.

Each path starts stopped, with the back bumper touching the center of a coral
station. It ends 1 m out from the center of a reef face, pointing at the face
and moving towards it at 0.5 m/s.

The robot has to stay 1.5 m or more away from the reef until it is in front of
the face it is going to. After that it can get as close as it needs to. The
planner doesn't know where the reef is, so that is done by adding waypoints
around it. The robot also has to be facing the AprilTag on that face for long
enough to see it while driving in.

Every path is planned by the running base_trajectory node and then checked:
does it start and end where it should, does the robot (the full square
including bumpers, not only its center) stay clear of the reef and the walls,
can it see the tag, and does it stay within the speed limit.

To run it, build and source the workspace, then
    roslaunch base_trajectory test_reef_paths_2025.launch
It starts its own planner using the 2025 robot's config, so nothing else has to be
running. It prints a line for each path, with any problems at the end of the
line, and then how many of the 24 paths are good. These are written to
the current directory:
    reef_paths_2025.json       every path and its measurements
    reef_paths_2025_field.png  all of the paths on the field, colored by speed
    reef_paths_2025_paths.png  each path by itself
Options to add to the end of the command:
    direct:=true               only send the start and end, no waypoints
    clearance:=1.5             distance to keep from the reef (m)
    view_time:=0.5             how long the tag has to be in view at the end (s)
    approach_speed:=1.5        speed limit for driving in to the reef (m/s)
    path_distance_limit:=0.05  try a different value than the robot's config (m)
    output:=/tmp/name.json     where to write the results
"""
import argparse
import json
import math
import sys
import time

import numpy as np

# Field size and AprilTag locations (x, y, yaw of the tag's normal) from
# allwpilib's 2025-reefscape-welded.json
FIELD_LENGTH = 17.548
FIELD_WIDTH = 8.052
STATION_TAGS = {
    'blue': {12: (0.851, 0.655, 54), 13: (0.851, 7.396, -54)},
    'red': {1: (16.697, 0.655, 126), 2: (16.697, 7.396, -126)},
}
REEF_TAGS = {
    'blue': {17: (4.074, 3.306, -120), 18: (3.658, 4.026, 180), 19: (4.074, 4.745, 120),
             20: (4.905, 4.745, 60), 21: (5.321, 4.026, 0), 22: (4.905, 3.306, -60)},
    'red': {6: (13.474, 3.306, -60), 7: (13.890, 4.026, 0), 8: (13.474, 4.745, 60),
            9: (12.643, 4.745, 120), 10: (12.227, 4.026, 180), 11: (12.643, 3.306, -120)},
}
REEF_CENTER = {'blue': (4.4895, 4.026), 'red': (13.0585, 4.026)}
REEF_INRADIUS = 0.8315  # center of the reef to the center of a face

# Drive base from the y2025_description model (0.7465 m) plus 3.25 inches of bumper on each side
ROBOT_SIZE = 0.912
REEF_STANDOFF = 1.0  # reef face to the center of the robot
FINAL_SPEED = 0.5

# The robot is in front of a face when its center is between the two ends of the face
REEF_FACE_WIDTH = 2 * REEF_INRADIUS * math.tan(math.pi / 6)
# It is facing the tag if the tag is less than this far from straight ahead,
FACING_ANGLE = math.radians(30)
# and the robot is less than this far from straight in front of the tag
TAG_VIEW_ANGLE = math.radians(60)

# x, y, z, yaw, pitch (up) on the robot from tagslam_launch/y2025/camera_poses.yaml, then
# fx, fy, cx, cy from scripts/jetson_install/calibration_files/ov2311_10_9_0_*.yaml. Lens distortion
# moves the edges of the image by less than 1%, so it isn't included
CAMERAS = [
    (0.284, 0.259, 0.215, -35.3, 18.0, 910.6, 910.7, 786.7, 625.9),
    (0.256, 0.324, 0.216, 68.6, 17.0, 905.3, 905.3, 796.1, 680.9),
    (0.282, -0.243, 0.214, 35.2, 17.8, 907.3, 907.6, 814.7, 620.1),
    (0.259, -0.312, 0.212, -69.4, 17.8, 910.9, 910.9, 812.2, 614.3),
]
IMAGE_SIZE = (1600, 1300)
TAG_SIZE = 0.1651
TAG_HEIGHT = 0.308
# minimum_tag_area and minimum_viewing_angle from tagslam_launch/y2025/tagslam_welded.yaml
MIN_TAG_AREA = 300  # pixels
MIN_TAG_SURFACE_ANGLE = math.radians(15)


def unit(angle):
    return np.array([math.cos(angle), math.sin(angle)])


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def reef_polygon(alliance, grow=0.0):
    """Corners of the reef, counterclockwise. The faces are at 0, 60, 120... degrees."""
    radius = (REEF_INRADIUS + grow) / math.cos(math.pi / 6)
    return np.array([np.array(REEF_CENTER[alliance]) + radius * unit(math.radians(30 + 60 * i)) for i in range(6)])


def field_edges():
    """Walls as (point, inward normal). The coral stations cut off the 4 corners."""
    edges = [((0, 0), (1, 0)), ((0, 0), (0, 1)), ((FIELD_LENGTH, FIELD_WIDTH), (-1, 0)), ((FIELD_LENGTH, FIELD_WIDTH), (0, -1))]
    for tags in STATION_TAGS.values():
        edges += [((x, y), unit(math.radians(yaw))) for x, y, yaw in tags.values()]
    return [(np.array(p, dtype=float), np.array(n, dtype=float)) for p, n in edges]


def footprint(x, y, yaw, size=ROBOT_SIZE):
    corners = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)]) * size / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return corners @ np.array([[c, s], [-s, c]]) + (x, y)


def point_segment_distance(points, a, b):
    t = np.clip(((points - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(points - a - t[:, None] * (b - a), axis=1).min()


def polygon_clearance(p, q):
    """Distance between two convex polygons. Negative is how far they overlap."""
    separation = -math.inf
    for poly in (p, q):
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            normal = np.array([b[1] - a[1], a[0] - b[0]])
            normal /= np.linalg.norm(normal)
            other = q if poly is p else p
            separation = max(separation, ((other - a) @ normal).min())
    if separation <= 0:
        return separation
    return min(min(point_segment_distance(p, a, b) for a, b in zip(q, np.roll(q, -1, axis=0))),
               min(point_segment_distance(q, a, b) for a, b in zip(p, np.roll(p, -1, axis=0))))


def start_pose(alliance, station):
    x, y, yaw = STATION_TAGS[alliance][station]
    yaw = math.radians(yaw)
    # The robot loads through its back, so it faces away from the station
    return (*(np.array((x, y)) + unit(yaw) * ROBOT_SIZE / 2), yaw)


def goal_pose(alliance, face):
    x, y, yaw = REEF_TAGS[alliance][face]
    yaw = math.radians(yaw)
    return (*(np.array((x, y)) + unit(yaw) * REEF_STANDOFF), wrap(yaw + math.pi))


def waypoints_around_reef(alliance, face, start, clearance, max_step, entry_offset):
    """Points (x, y, yaw) to drive through to get in front of a face without getting close to the reef.

    The last one is in front of the face, already pointing at the tag. It is entry_offset to the side
    the robot is coming from, so that it can turn towards the reef sooner. If the reef is in the
    way of getting there, the others are on a circle around it, going whichever way is shorter.
    The robot faces the reef while it drives around it.
    """
    center = np.array(REEF_CENTER[alliance])
    x, y, yaw = REEF_TAGS[alliance][face]
    normal = unit(math.radians(yaw))
    entry = np.array((x, y)) + normal * (clearance + ROBOT_SIZE / 2)
    # With the robot facing the center, this keeps the bumper far enough from the points of the reef
    radius = REEF_INRADIUS / math.cos(math.pi / 6) + clearance + ROBOT_SIZE / 2

    a, b = np.array(start[:2]) - center, entry - center
    points = []
    turn = wrap(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0]))
    direction = math.copysign(1, turn)
    b += np.array([normal[1], -normal[0]]) * direction * min(entry_offset, abs((a - b) @ [normal[1], -normal[0]]))
    if point_segment_distance(np.zeros((1, 2)), a, b) < np.linalg.norm(b) - 1e-6:
        # Leave the start along the line which just touches the circle, then follow the circle
        start_angle = math.atan2(a[1], a[0])
        turn = wrap(math.atan2(b[1], b[0]) - start_angle)
        tangent = math.acos(min(1, radius / np.linalg.norm(a)))
        remaining = abs(turn) - tangent
        count = max(0, math.ceil(remaining / max_step))
        for i in range(count):
            angle = start_angle + direction * (tangent + remaining * i / count)
            points.append((*(center + radius * unit(angle)), wrap(angle + math.pi)))
    entry = center + b
    return [*points, (*entry, math.atan2(y - entry[1], x - entry[0]))]


def cameras_seeing_tag(pose, tag):
    """Number of cameras which have all of the tag in their image, large enough to use."""
    tag_yaw = math.radians(tag[2])
    side = np.array([-math.sin(tag_yaw), math.cos(tag_yaw), 0]) * TAG_SIZE / 2
    up = np.array([0, 0, TAG_SIZE / 2])
    corners = np.array([tag[0], tag[1], TAG_HEIGHT]) + [side + up, side - up, -side - up, -side + up]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    seen = 0
    for x, y, z, yaw, pitch, fx, fy, cx, cy in CAMERAS:
        position = np.array([pose[0] + c * x - s * y, pose[1] + s * x + c * y, z])
        yaw, pitch = pose[2] + math.radians(yaw), math.radians(pitch)
        forward = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
        right = np.array([math.sin(yaw), -math.cos(yaw), 0])
        rays = corners - position
        depth = rays @ forward
        # Angle between where the camera is pointing and the surface of the tag
        surface_angle = math.asin(np.clip(-forward @ [math.cos(tag_yaw), math.sin(tag_yaw), 0], -1, 1))
        if depth.min() <= 0.05 or surface_angle < MIN_TAG_SURFACE_ANGLE:
            continue
        u, v = cx + fx * (rays @ right) / depth, cy + fy * (rays @ np.cross(forward, right)) / depth
        area = abs(u @ np.roll(v, -1) - v @ np.roll(u, -1)) / 2
        in_image = u.min() >= 0 and u.max() < IMAGE_SIZE[0] and v.min() >= 0 and v.max() < IMAGE_SIZE[1]
        seen += bool(in_image and area >= MIN_TAG_AREA)
    return seen


def time_until_end(t, good):
    """How long good was continuously true for at the end of the path."""
    bad = np.flatnonzero(~np.array(good))
    if len(bad) == 0:
        return t[-1] - t[0]
    return t[-1] - t[bad[-1] + 1] if bad[-1] + 1 < len(t) else 0.0


def analyze(case, result):
    """Measure a path. result has t, x, y, yaw, vx, vy, omega arrays."""
    alliance, params, tag = case['alliance'], case['params'], REEF_TAGS[case['alliance']][case['face']]
    t, x, y, vx, vy, omega = (np.array(result[k]) for k in ('t', 'x', 'y', 'vx', 'vy', 'omega'))
    yaw = np.unwrap(result['yaw'])
    reef = reef_polygon(alliance)
    walls = field_edges()
    reef_clearance, wall_clearance = [], []
    for pose in zip(x, y, yaw):
        robot = footprint(*pose)
        reef_clearance.append(polygon_clearance(robot, reef))
        wall_clearance.append(min(((robot - p) @ n).min() for p, n in walls))
    reef_clearance, wall_clearance = np.array(reef_clearance), np.array(wall_clearance)

    # Position relative to the tag, out from the reef and sideways
    normal = unit(math.radians(tag[2]))
    offset = np.stack([x - tag[0], y - tag[1]], axis=1)
    out, sideways = offset @ normal, np.abs(offset @ [-normal[1], normal[0]])
    # There's no limit on how close to the reef it gets once it is in front of the face
    drive_in_time = time_until_end(t, (sideways < REEF_FACE_WIDTH / 2) & (out > 0))
    going_around = t < t[-1] - drive_in_time
    bearing = np.arctan2(-offset[:, 1], -offset[:, 0])
    facing = (np.abs(wrap(bearing - yaw)) < FACING_ANGLE) & (np.arctan2(sideways, out) < TAG_VIEW_ANGLE)
    cameras = np.array([cameras_seeing_tag(pose, tag) for pose in zip(x, y, yaw)])

    angles = yaw[:, None] + np.radians([45, 135, 225, 315])
    r = params['drive_base_radius']
    wheels = np.hypot(vx[:, None] - omega[:, None] * r * np.sin(angles), vy[:, None] + omega[:, None] * r * np.cos(angles))
    dt = np.diff(t)
    goal, start = case['goal'], case['start']
    toward_reef = unit(goal[2])
    # Fastest possible time for the straight line and turn, ignoring the reef.
    distance = math.hypot(goal[0] - start[0], goal[1] - start[1]) + r * abs(wrap(goal[2] - start[2]))
    v, a, d = params['max_vel'], params['max_linear_acc'], params['max_linear_dec']
    peak = min(v, math.sqrt((2 * a * d * distance + a * FINAL_SPEED ** 2) / (a + d)))
    ideal = peak / a + (peak - FINAL_SPEED) / d + max(0, distance - peak ** 2 / (2 * a) - (peak ** 2 - FINAL_SPEED ** 2) / (2 * d)) / peak
    # How far the heading goes outside of the range between the first and last heading
    overshoot = max(0, yaw.max() - max(yaw[0], yaw[-1])) + max(0, min(yaw[0], yaw[-1]) - yaw.min())
    accel = np.hypot(np.diff(vx) / dt, np.diff(vy) / dt)
    m = {
        'time': t[-1], 'ideal_time': ideal,
        'length': np.hypot(np.diff(x), np.diff(y)).sum(),
        'reef_clearance': reef_clearance[going_around].min(), 'wall_clearance': wall_clearance.min(),
        'closest_to_reef': reef_clearance.min(), 'drive_in_time': drive_in_time,
        'facing_time': time_until_end(t, facing & (cameras > 0)), 'tag_visible_time': dt[cameras[1:] > 0].sum(),
        'max_wheel_speed': wheels.max(), 'mean_speed': np.hypot(np.diff(x), np.diff(y)).sum() / t[-1],
        'max_accel': accel.max(), 'max_accel_time': t[int(np.argmax(accel))],
        'max_yaw_rate': math.degrees(np.abs(omega).max()), 'max_yaw_accel': np.abs(np.diff(omega) / dt).max(),
        'turn': math.degrees(yaw[-1] - yaw[0]), 'yaw_overshoot': math.degrees(overshoot),
        'start_error': math.hypot(x[0] - start[0], y[0] - start[1]),
        'goal_error': math.hypot(x[-1] - goal[0], y[-1] - goal[1]), 'goal_yaw_error': math.degrees(abs(wrap(yaw[-1] - goal[2]))),
        'final_speed_toward_reef': vx[-1] * toward_reef[0] + vy[-1] * toward_reef[1],
        'final_speed_sideways': abs(vy[-1] * toward_reef[0] - vx[-1] * toward_reef[1]),
        'final_yaw_rate': math.degrees(omega[-1]),
    }
    problems = []
    if m['closest_to_reef'] < 0:
        problems.append('hits the reef')
    elif m['reef_clearance'] < case['clearance'] - 0.02:
        problems.append('too close to the reef')
    if m['wall_clearance'] < -0.01:
        problems.append('hits the wall')
    if m['facing_time'] < case['view_time']:
        problems.append('tag not seen for long enough')
    if m['max_wheel_speed'] > v * 1.02:
        problems.append('too fast')
    if m['start_error'] > 0.005 or m['goal_error'] > 0.005 or m['goal_yaw_error'] > 0.5:
        problems.append('wrong start or end')
    if abs(m['final_speed_toward_reef'] - FINAL_SPEED) > 0.02 or m['final_speed_sideways'] > 0.02:
        problems.append('wrong final speed')
    result['reef_clearance'], result['wall_clearance'] = reef_clearance.tolist(), wall_clearance.tolist()
    result['cameras'], result['facing'] = cameras.tolist(), facing.tolist()
    return {k: float(v) for k, v in m.items()}, problems


def make_cases(args, params):
    for alliance in args.alliance:
        for station in STATION_TAGS[alliance]:
            for face in REEF_TAGS[alliance]:
                start, goal = start_pose(alliance, station), goal_pose(alliance, face)
                around = []
                if not args.direct:
                    around = waypoints_around_reef(alliance, face, start, args.clearance + args.margin, math.radians(args.max_step), args.entry_offset)
                yield {'alliance': alliance, 'station': station, 'face': face, 'start': start, 'goal': goal, 'waypoints': around,
                       'clearance': args.clearance, 'view_time': args.view_time, 'params': params}


def make_request(case, args):
    from base_trajectory_msgs.msg import Constraint, PathOffsetLimit
    from base_trajectory_msgs.srv import GenerateSplineRequest
    from geometry_msgs.msg import Point
    from trajectory_msgs.msg import JointTrajectoryPoint
    start, goal, around, params = case['start'], case['goal'], case['waypoints'], case['params']
    request = GenerateSplineRequest()
    request.header.frame_id = 'map'
    request.points.append(JointTrajectoryPoint(positions=start, velocities=[0, 0, 0]))
    for x, y, yaw in around:
        # The planner turns by the difference between headings, so don't jump by 360 degrees
        previous = request.points[-1].positions[2]
        request.points.append(JointTrajectoryPoint(positions=[x, y, previous + wrap(yaw - previous)]))
    previous = request.points[-1].positions[2]
    request.points.append(JointTrajectoryPoint(positions=[*goal[:2], previous + wrap(goal[2] - previous)],
                                               velocities=[*(FINAL_SPEED * unit(goal[2])), 0]))
    if around and args.waypoint_offset > 0:
        # Leave the last one alone, that's what gets the robot in front of the right face
        limit = args.waypoint_offset
        request.path_offset_limit = [PathOffsetLimit(), *[PathOffsetLimit(-limit, limit, -limit, limit) for _ in around[:-1]], PathOffsetLimit(), PathOffsetLimit()]
    if around and args.approach_speed:
        corners = np.array([around[-1][:2], goal[:2]])
        low, high = corners.min(axis=0) - 0.1, corners.max(axis=0) + 0.1
        # Every limit has to be set, 0 means 0 rather than the default
        request.constraints.append(Constraint(
            corner1=Point(*low, 0), corner2=Point(*high, 0), max_vel=args.approach_speed, path_limit_distance=params['path_distance_limit'],
            max_accel=params['max_linear_acc'], max_decel=params['max_linear_dec'], max_cent_accel=params['max_cent_acc']))
    return request


def path_to_arrays(response):
    poses, velocities = response.path.poses, response.path_velocity.poses
    start = poses[0].header.stamp
    return {
        't': [(p.header.stamp - start).to_sec() for p in poses],
        'x': [p.pose.position.x for p in poses], 'y': [p.pose.position.y for p in poses],
        'yaw': [2 * math.atan2(p.pose.orientation.z, p.pose.orientation.w) for p in poses],
        # Yaw rate is in position.z for velocity paths
        'vx': [p.pose.position.x for p in velocities], 'vy': [p.pose.position.y for p in velocities],
        'omega': [p.pose.position.z for p in velocities],
    }


def publish_field_map(resolution=0.05):
    """Publish the reefs and the walls as a map for the obstacle cost to use."""
    import rospy
    from nav_msgs.msg import OccupancyGrid
    margin = 1.0  # so that the walls are part of the map
    grid = OccupancyGrid()
    grid.header.frame_id = 'map'
    grid.info.resolution = resolution
    grid.info.width, grid.info.height = (math.ceil((size + 2 * margin) / resolution) for size in (FIELD_LENGTH, FIELD_WIDTH))
    grid.info.origin.position.x = grid.info.origin.position.y = -margin
    grid.info.origin.orientation.w = 1
    x, y = np.meshgrid((np.arange(grid.info.width) + 0.5) * resolution - margin, (np.arange(grid.info.height) + 0.5) * resolution - margin)
    blocked = np.zeros(x.shape, dtype=bool)
    for point, normal in field_edges():
        blocked |= (x - point[0]) * normal[0] + (y - point[1]) * normal[1] < 0
    for center in REEF_CENTER.values():
        sides = [(x - center[0]) * c + (y - center[1]) * s for c, s in (unit(math.radians(60 * i)) for i in range(6))]
        blocked |= np.max(sides, axis=0) < REEF_INRADIUS
    grid.data = (blocked * 100).astype(np.int8).flatten().tolist()
    publisher = rospy.Publisher('map', OccupancyGrid, queue_size=1, latch=True)
    publisher.publish(grid)
    return publisher


def main():
    import rospy
    from base_trajectory_msgs.srv import GenerateSpline
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', default='reef_paths_2025.json')
    parser.add_argument('--alliance', nargs='+', default=['blue', 'red'], choices=['blue', 'red'])
    parser.add_argument('--direct', action='store_true', help="only send the start and end, don't add waypoints around the reef")
    parser.add_argument('--clearance', type=float, default=1.5, help='distance to keep between the bumpers and the reef, until in front of the target face')
    parser.add_argument('--margin', type=float, default=0.05, help='extra clearance to use for the waypoints')
    parser.add_argument('--view-time', type=float, default=0.5, help='how long the robot has to see the tag for at the end of the path')
    parser.add_argument('--max-step', type=float, default=30, help='most degrees around the reef between waypoints')
    parser.add_argument('--entry-offset', type=float, default=0.4, help='how far to the side of the middle of the target face to get in front of it')
    parser.add_argument('--waypoint-offset', type=float, default=0, help='how far the optimizer can move the waypoints in x and y')
    parser.add_argument('--approach-speed', type=float, default=0, help='speed limit for driving in from the last waypoint')
    parser.add_argument('--plot', action='store_true', help='also draw the paths')
    args = parser.parse_args(rospy.myargv()[1:])

    rospy.init_node('reef_paths_2025')
    field_map = publish_field_map()  # noqa: F841 - has to stay in scope for the map to be available
    rospy.wait_for_service('base_trajectory/spline_gen', 20)
    rospy.sleep(1.0)  # give the costmap time to load the map
    params = {k: rospy.get_param(k)
              for k in ('max_vel', 'max_linear_acc', 'max_linear_dec', 'max_cent_acc', 'drive_base_radius', 'path_distance_limit', 'use_obstacle_cost')}
    print(' '.join(f'{k}={v}' for k, v in params.items()))
    plan = rospy.ServiceProxy('base_trajectory/spline_gen', GenerateSpline)

    results, failures = [], 0
    print('station face points  time ideal  reef  wall facing wheel accel  turn speed  plan  problems')
    for case in make_cases(args, params):
        request = make_request(case, args)
        begin = time.monotonic()
        try:
            response = plan(request)
        except rospy.ServiceException as e:
            print(f"{case['station']:>7} {case['face']:>4}  planning failed: {e}")
            results.append({**case, 'problems': ['planning failed']})
            failures += 1
            continue
        planning_ms = 1000 * (time.monotonic() - begin)
        path = path_to_arrays(response)
        metrics, problems = analyze(case, path)
        metrics['planning_ms'] = planning_ms
        failures += bool(problems)
        results.append({**case, 'path': path, 'metrics': metrics, 'problems': problems})
        print('{station:>7} {face:>4} {points:>6} {time:5.2f} {ideal_time:5.2f} {reef_clearance:5.2f} {wall_clearance:5.2f} {facing_time:6.2f} '
              '{max_wheel_speed:5.2f} {max_accel:5.1f} {turn:5.0f} {final_speed_toward_reef:5.2f} {planning_ms:5.0f}  {why}'.format(
                  station=case['station'], face=case['face'], points=len(request.points), why=', '.join(problems), **metrics))
    with open(args.output, 'w') as f:
        json.dump(results, f)
    if args.plot:
        from plot_reef_paths_2025 import plot_results
        plot_results(results, args.output)
    print(f'{len(results) - failures} of {len(results)} paths are good, results are in {args.output}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
