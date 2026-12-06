from __future__ import annotations

import json
import sys

import numpy as np

from slam_for_ada.calib.rectify import PairRectifier
from slam_for_ada.calib.rig import load_rig
from slam_for_ada.config import PROJECT_ROOT,load_config
from slam_for_ada.dataio.bag_reader import list_bags
from slam_for_ada.datatypes import CameraPair
from slam_for_ada.pipeline import VisionPipeline
from slam_for_ada.slam.frames import base_from_floor,invert,make_T,rect_from_cam0,static_tf_command
from slam_for_ada.slam.ros2_bag import LEFT_FRAME,RIGHT_FRAME,TOPICS,rectified_frames,write_stereo_bag


def _arg(argv: list[str],name: str,default: str) -> str:
    return argv[argv.index(name) + 1] if name in argv else default


def main(argv: list[str]) -> None:
    right_cam=int(_arg(argv,"-right-cam","2"))
    stride=int(_arg(argv,"-stride","1"))
    cfg=load_config()
    out=PROJECT_ROOT/_arg(argv,"--out","data/slam/isec4_stereo")
    slam_dir=out.parent
    slam_dir.mkdir(parents=True,exist_ok=True)
    if out.exists():
        raise SystemExit(f"{out} already exists; delete it or pass --out")

    bags=list_bags(cfg.path("bags"))
    if not bags:
        raise SystemExit(f"no .bag files in {cfg.path('bags')}")
    rig=load_rig(cfg.path("calibration")/"cams_calib.yaml")
    try:
        floor=VisionPipeline(cfg).pooled_floor()
    except (ValueError,FileNotFoundError) as e:
        raise SystemExit(f"could not get the pooled floor ({e}); run scripts/extract_frames.py first") from e
    rect=PairRectifier(rig,CameraPair(0,right_cam))
    T_base_cam0=base_from_floor(floor)
    T_base_left=T_base_cam0 @ invert(rect_from_cam0(rect.R1))
    T_left_right=make_T(np.eye(3),np.array([rect.baseline_m,0.0,0.0]))

    frames={
        "pair": [0,right_cam],
        "stride": stride,
        "camera_height_m": float(floor.d),
        "floor_normal_cam0": floor.normal.tolist(),
        "T_base_cam0": T_base_cam0.tolist(),
        "R1": rect.R1.tolist(),
        "P1": rect.P1.tolist(),
        "P2": rect.P2.tolist(),
        "baseline_m": rect.baseline_m,
    }
    (slam_dir/"frames.json").write_text(json.dumps(frames,indent=1))

    print(f"{len(bags)} bags,pair cam0-cam{right_cam} (baseline {rect.baseline_m:.3f} m),stride {stride},camera height {floor.d:.3f} m")
    n=write_stereo_bag(out,rectified_frames(bags,rect,right_cam,stride),rect.P1,rect.P2,rect.size)
    print(f"wrote {n} stereo pairs to {out}")

    tf1=static_tf_command(T_base_left,"base_link",LEFT_FRAME)
    tf2=static_tf_command(T_left_right,LEFT_FRAME,RIGHT_FRAME)
    rel=out.relative_to(PROJECT_ROOT).as_posix()
    script=f"""#!/usr/bin/env bash

    (slam_dir/"run_rtabmap.sh").write_text(script,encoding="utf-8")
    print(f"wrote {slam_dir/'frames.json'} and {slam_dir/'run_rtabmap.sh'}")

if __name__ == "__main__":
    main(sys.argv[1:])
