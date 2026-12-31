# base_trajectory follow-ups

Problems found while fixing and testing the planner in December 2026 which are not fixed yet.
"Measured" means it was reproduced by running the code. "Read" means it was only
found by reading it.

## Fix before relying on these paths

1. **`behaviors/src/2025_align_to_reef_tagslam_base_traj.py`, `odometry_callback()`: wrong starting
   position and velocity.** It applies `lookup_transform("odom", "map")` to an odom pose, which is the
   inverse of the transform it needs. It also transforms the velocity as if it were a pose, which adds
   the odom to map offset to it. The planner now uses the starting velocity as a real speed, so this
   matters more than it used to. Fix: send the first point as exactly (0,0,0), which the planner treats
   as the robot's current position, and rotate the odom twist into the header frame. (Read)
2. **`path_follower/src/path_follower.cpp`, `run()`: reads before the start of the path.** `index` and
   `now_index` can be 0 when the current time is at or before the first sample, and then
   `poses[index - 1]` and `vec_path_length_[now_index - 1]` are out of range. (Read)
3. **`path_follower/src/path_follower.cpp`, `run()`: heading jumps at +/-180 degrees.** Yaw is
   interpolated without unwrapping it, so between samples on either side of 180 the commanded heading
   sweeps through 0. (Read)
4. **`behaviors/src/path_to_apriltag.cpp`: action never finishes if planning fails.** It returns
   without calling `setAborted()`. The planner now returns false for bad requests rather than crashing,
   so this is easier to hit. (Read)
5. **`behaviors/src/game_piece_path_gen.cpp`: no velocity path.** Only the position path is sent on, and
   `path_follower` rejects a path when the two have different lengths. Also check the frame of the last
   point: it is meant to be relative to the robot, but is sent in the header (camera) frame. (Read)

## Planner limits

6. **Starting speed the path can't follow.** Moving sideways or backwards relative to the goal at
   1 m/s or more still gives a step in velocity at the first sample (1 m/s sideways: 55 m/s^2, 2 m/s:
   208 m/s^2). A warning is logged. It needs a braking segment added to the start of the path. (Measured)
7. **Acceleration limits are applied separately.** x-y, centripetal and rotational acceleration each stay
   within their own limit, but they add up at the wheel. x-y reached about 13 m/s^2 with 9 configured.
   A combined per-wheel limit would fix this. (Measured)
8. **Requested velocity at an interior waypoint sets direction only.** The robot goes through at
   whatever speed the profile picks. An interior velocity of (0,0,0) does not stop the robot. (Measured)
9. **`path_offset_limit`.** Offsets are applied along the path frame's x and y without rotating them
   from the header frame. They aren't checked for NaN. A limit on the first point can move the start of
   the path away from the robot. Equal non-zero min and max values are ignored. (Read)
10. **Obstacle cost depends on sample spacing.** It is summed per sample instead of per meter, so changing
    `dist_between_arc_lengths` also changes how strongly obstacles are avoided. (Read)
11. **Obstacle potential isn't a true distance.** It is row distance plus column distance to a free cell,
    so it jumps at some edges and is flat where both the row and the column are fully blocked, such as
    corners. A two-pass distance transform would fix it, but changes results for every map. (Read)
12. **Costmap is read without its lock.** `ObstacleCalculator` should hold `costmap->getMutex()` while it
    uses the map. (Read)
13. **Constraint zones with `max_accel`, `max_decel` or `max_cent_accel` left at 0** can make a request
    fail with an unhelpful message, if the path starts or ends inside the zone. Either treat 0 as not set
    or say what is wrong. (Read)
14. **`path_dist_between_arc_lengths` defaults to 0.30 m**, much coarser than any robot's config. (Read)

## Coral station to reef paths

From `roslaunch base_trajectory test_reef_paths_2025.launch`, which plans all 24 paths from the 2025
coral stations to the sides of the reef. All of these were measured.

| Request | `path_distance_limit` | Paths passing every check |
|---|---|---|
| Start and end only | 0.05 m | 0 of 24, 8 of them drive into the reef |
| Start and end only | 0.5 m (2025 config) | 4 of 24, 8 of them drive into the reef |
| Waypoints around the reef | 0.05 m | 8 of 24, the rest are 2 to 4 cm too close to the reef |
| Waypoints around the reef | 0.5 m (2025 config) | 24 of 24 |

21. **`behaviors/src/2025_align_to_reef_tagslam_base_traj.py` sends only a start and an end.** From a coral
    station to the far side of the reef, that goes straight through the reef. Add waypoints the way
    `waypoints_around_reef()` in `test/reef_paths_2025.py` does. The same file has x = 4.047 for tag 17,
    the field drawing and tagslam have 4.074. Tags 20 and 22 are 4.908 instead of 4.905.
    `2025_auto_rotating.py` has the same numbers.
22. **`path_distance_limit` is still 0.05 in the 2023 config.** It was the same in the 2025 one until
    this test showed it is too tight. Paths turn into straight lines with a corner at each waypoint. The robot
    slows down for each one, which takes up to 0.29 s longer than a limit of 0.5 m. It also leaves no
    room to turn to the requested direction at the end: with only a start and an end, no path got to the
    requested 0.5 m/s. The 2023 config wasn't tested.
23. **A constraint zone can't raise a limit**, only lower it. So a request can't ask for more room to
    curve in one part of the field. The only way is changing `path_distance_limit` for every path.
24. **Obstacle cost can't get a path with only 2 points around anything.** There's no waypoint for the
    optimizer to move. Adding one in the middle which can move 3 m, with obstacle cost on and a 2 m path limit, got
    all 12 blue paths past the reef with 0.05 m or more to spare. The planner could add that by itself.
25. **`path_offset_limit` doesn't know about the reef.** Letting waypoints move 0.3 m brings the robot
    as close as 1.20 m rather than 1.5 m, and obstacle cost with 1.1 m inflation doesn't prevent it.
26. **The optimizer and the final path use different sample spacing** (0.035 and 0.01 m in the 2025 config). In a
    tight turn they don't agree on the speed limit, so the optimizer thinks the path is faster than it is. For
    station 12 to face 18 with only a start and an end, the last point is limited to 0.35 m/s while optimizing
    and 0.22 m/s in the final path.
27. **`max_cent_acc: 4.0` is less than half of `max_linear_acc: 9.0`.** Raising it to 9 makes these paths up to
    0.25 s faster. Check what the wheels can hold on carpet before changing it.

## GPU obstacle code

The CPU version is the default. On a desktop 3080 Ti with its data copies, the GPU was slower at every
size the planner uses:

| Median time | CPU | GPU |
|---|---|---|
| Obstacle potentials, 331x161 map | 0.05 ms | 0.33 ms |
| Obstacle potentials, 1655x805 map | 1.5 ms | 2.1 ms |
| Path cost, 200 samples, 331x161 map | 0.002 ms | 0.057 ms |

15. **Measure on the Jetson.** Its CPU is slower and it can share memory with the GPU, so the result
    could differ there. Pass `useCuda = true` to `ObstacleCalculator` for the potentials. The GPU path
    cost is only reachable from `test_obstacle_cost`.
16. **CUDA compile options are ignored.** `CMakeLists.txt` calls `add_compile_options()` after
    `add_executable()`, so the `-gencode` and `-O3` lines don't apply to the node. Move them above it.
    (Measured: they are missing from the generated flags)
17. **`test_obstacle_cost` and `test_obstacle_gradient` aren't built.** They are inside `if (0)`.

## Cleanup

18. `behaviors/src/auto_node.cpp` isn't in `behaviors/CMakeLists.txt`, so nothing builds it. The robot
    runs `auto_node.py`. Its velocity path code was updated to match anyway. Delete it or build it.
19. `path_follower/src/map_rel_path_follower_server.cpp`: the "Setting inital Y command" message prints
    the X position and velocity.
20. `velocity_waypoints` in the response holds the requested final velocity, even when
    `optimize_final_velocity` picked a different one. Nothing reads it today.
