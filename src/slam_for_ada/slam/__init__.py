"""Level 3: SLAM compliance map.

RTAB-Map builds the map and trajectory from the same bags Level 2 measured on; this package prepares its input
(``ros2_bag``), reads its output back (``trajectory``, ``maps``), places every Level 2 feature in the map frame
(``place``), draws the compliance map (``render``) and checks it (``validate``).

SLAM side (map + trajectory)
----------------------------
frames       transforms between cam0, the rectified stereo frame and a gravity-aligned base_link
ros2_bag     RTAB-Map's input: rectified cam0/cam2 stereo + camera_info as a ROS 2 bag (scripts/make_slam_bag.py)
trajectory   RTAB-Map's camera path; ``pose_at(t_ns)`` gives the base_link pose at any keyframe time
maps         reads RTAB-Map's output back: optimized path, odometry, point cloud, occupancy grid

Frames
------
map         RTAB-Map's world frame. z up (gravity), because ``base_link`` is gravity-aligned and RTAB-Map starts the
            map at the first ``base_link`` pose.
base_link   On the floor directly below cam0, z = floor normal (up), x = cam0's viewing direction projected onto the
            floor. Fixed to the rig, derived from the pooled floor plane (``frames.base_from_floor``).
cam0        OpenCV optical frame of the reference camera (undistorted grid), the frame Level 2 measures in.
stereo_left_optical   cam0 after stereo rectification (rotated by ``R1``), the frame RTAB-Map's images are in.
"""
