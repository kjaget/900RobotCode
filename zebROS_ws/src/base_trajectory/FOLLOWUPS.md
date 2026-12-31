# base_trajectory follow-ups

Problems found while fixing the planner in December 2026 which are not fixed yet.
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
