# Stereo Visual SLAM for ADA Compliance: Level 2

EECE5554 project. Measures doors, hallways and wall-object heights from a calibrated
5-camera rig walking ISEC 4th floor, then reports PASS / FAIL against ADA thresholds and
compares every measurement to tape-measure ground truth.

- Results, limitations and every figure: `docs/LEVEL2_VISION_RESULTS.md`
- Data, provenance, calibration: `data/README.md`
- The original proposal PDF is kept out of the repo (it lists team members' contact details)

## Setup

Python 3.12 (not 3.14).

```
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

## Layout

```
config/                default.yaml, ada_rules.yaml          (all tunable numbers)
data/                  raw bags, calibration, ground truth, cache   (see data/README.md)
docs/                  results write-up
outputs/               generated tables, figures, videos (git-ignored)
scripts/               command-line entry points
src/slam_for_ada/
  datatypes.py config.py                       shared types and settings
  pipeline.py                                  orchestrator: floor, per-frame depth, measure, fuse
  features.py fusion.py floor_pool.py          per-kind measurement, repeated-observation fusion, shared floor
  tracking.py auto.py                          visual-odometry tracking; measuring from detection masks
  dataio/              bag_reader, frame_cache, annotations
  calib/               rig, rectify, calib_check
  vision/              frame_quality, stereo_depth, learned_stereo, hybrid_depth, multibaseline,
                       floor_plane, door_detector, open_vocab, auto_measure, mono_depth,
                       homography, width, height, protrusion, temporal_fusion
  imu/                 gravity
  ada/                 rules, evaluate
  eval/                ground_truth, minimal_scorer, sampling, floor_scatter  (metrics, ablation, report: still stubs)
  viz/                 overlays
tests/                 one test file per module
```

Level 3: SLAM map

RTAB-Map builds a map and camera path from the same bags Level 2 measures on, so each Level 2 result can be placed on the map. Two parts: the SLAM side (below, done) produces the map and trajectory; the map side (placing features, the compliance map figure, validation) uses them.

1. Build RTAB-Map's input (any OS, repo venv, after extract_frames.py):

python scripts/make_slam_bag.py                   # rectified cam0 + cam2 stereo -> data/slam/isec4_stereo (ROS 2 bag, ~4 GB)
python scripts/make_slam_bag.py --stride 2        # every 2nd frame (10 Hz, ~2 GB)
python scripts/make_slam_bag.py --right-cam 4     # wider 0.66 m baseline pair instead of 0.33 m

It also writes data/slam/frames.json (the camera-to-floor transform RTAB-Map and the map side must share) and data/slam/run_rtabmap.sh. data/slam/ is git-ignored; share it by Drive or USB.

2. Run RTAB-Map (Ubuntu 24.04 + ROS 2 Jazzy; WSL2 works on Windows), from the repo root:

sudo apt install ros-jazzy-rtabmap-ros
source /opt/ros/jazzy/setup.bash
bash data/slam/run_rtabmap.sh

The script publishes the camera transforms, starts RTAB-Map in stereo mode, plays the bag, and records the result to data/slam/rtabmap_out. When playback ends, wait for the last loop closure in rtabmap_viz, then Ctrl-C the recorder. Sanity check: the route should close into a loop and stay level (one floor).

3. Use the output (map side):

```python
from slam_for_ada.slam.trajectory import Trajectory, densify
from slam_for_ada.slam.maps import OccupancyGrid, load_cloud

path = Trajectory.from_ros2_path("data/slam/rtabmap_out")          # optimized path (/rtabmap/mapPath)
odom = Trajectory.from_ros2_odometry("data/slam/rtabmap_out")      # 20 Hz odometry (/rtabmap/odom)
traj = densify(path, odom)                                         # optimized path at odometry rate
T_map_base = traj.pose_at(t_ns)                                    # 4x4 pose at a Level 2 keyframe time (None if unknown)
cloud = load_cloud("data/slam/rtabmap_out")                        # (N, 3) map point cloud
grid = OccupancyGrid.from_bag("data/slam/rtabmap_out")             # 2D occupancy grid
# cam0 -> map:  T_map_base @ T_base_cam0, with T_base_cam0 from data/slam/frames.json
```

Frames: map is z-up with the floor at z = 0; base_link sits on the floor under cam0; Level 2 measures in cam0. Details in the docstrings of src/slam_for_ada/slam/__init__.py and frames.py.

## Web app

> Student course project. Results may be wrong; this is not a legal ADA inspection or professional advice.

```
uv pip install --python .venv/Scripts/python.exe -e . "streamlit==1.68.0" "streamlit-image-coordinates==0.4.1"
.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py --server.port 8765
```

Six views. A few ISEC frames ship in `app/sample_data/` (people blurred), so the app runs without the recordings.
Frames are from NUFR-M3F: Kaveti et al., "Challenges of Indoor SLAM", IEEE CASE 2023, doi:10.1109/CASE56687.2023.10260618.

- **Compliance check**: runs the ADA checks live, as a checklist with a summary.
- **Measure your own**: click to measure on an ISEC sample (four camera pairs fused) or an uploaded rectified stereo pair (one pair, experimental).
  Results on other cameras are unvalidated.
- **See inside**: five cameras, rectification, depth, floor and height map for a frame.
- **Break calibration**: add calibration errors and watch measured heights and verdicts change.
- **Pass or fail lab**: sliders showing how value, uncertainty and limits give a verdict.
- **About**: the ISEC building and the ADA limits being checked.

The side panel shows `app/assets/northeastern_logo.png` if present.
