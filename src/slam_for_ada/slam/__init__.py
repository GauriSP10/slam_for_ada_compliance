"""Level 3: SLAM compliance map.

RTAB-Map builds the map and trajectory from the same bags Level 2 measured on; this package prepares its input
(``ros2_bag``), reads its output back (``trajectory``, ``maps``), places every Level 2 feature in the map frame
(``place``), draws the compliance map (``render``) and checks it (``validate``).

Frames
------
map         RTAB-Map's world frame. z up (gravity), because ``base_link`` is gravity-aligned and RTAB-Map starts the
            map at the first ``base_link`` pose.
base_link   On the floor directly below cam0, z = floor normal (up), x = cam0's viewing direction projected onto the
            floor. Fixed to the rig, derived from the pooled floor plane (``frames.base_from_floor``).
cam0        OpenCV optical frame of the reference camera (undistorted grid), the frame Level 2 measures in.
stereo_left_optical   cam0 after stereo rectification (rotated by ``R1``), the frame RTAB-Map's images are in.
"""
