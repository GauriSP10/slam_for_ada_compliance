from __future__ import annotations

from collections.abc import Iterable,Iterator,Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

LEFT_FRAME="stereo_left_optical"
RIGHT_FRAME="stereo_right_optical"
TOPICS={
    "left_image": "/stereo/left/image_rect",
    "right_image": "/stereo/right/image_rect",
    "left_info": "/stereo/left/camera_info",
    "right_info": "/stereo/right/camera_info",
}


@dataclass(frozen=True)
class StereoFrame:
    t_ns: int
    left_bgr: np.ndarray
    right_bgr: np.ndarray


def _typestore():
    from rosbags.typesys import Stores,get_typestore
    return get_typestore(Stores.ROS2_JAZZY)


def _header(ts,t_ns: int,frame_id: str):
    Time=ts.types["builtin_interfaces/msg/Time"]
    Header=ts.types["std_msgs/msg/Header"]
    return Header(stamp=Time(sec=int(t_ns // 1_000_000_000),nanosec=int(t_ns % 1_000_000_000)),frame_id=frame_id)


def _image(ts,t_ns: int,frame_id: str,img: np.ndarray):
    Image=ts.types["sensor_msgs/msg/Image"]
    if img.ndim==2:
        enc,step="mono8",img.shape[1]
    else:
        enc,step="bgr8",img.shape[1] * 3
    return Image(
        header=_header(ts,t_ns,frame_id),
        height=img.shape[0],
        width=img.shape[1],
        encoding=enc,
        is_bigendian=0,
        step=step,
        data=np.ascontiguousarray(img,dtype=np.uint8).reshape(-1),
    )


def camera_info(ts,t_ns: int,frame_id: str,P: np.ndarray,size: tuple[int,int]):
    CameraInfo=ts.types["sensor_msgs/msg/CameraInfo"]
    Roi=ts.types["sensor_msgs/msg/RegionOfInterest"]
    P=np.asarray(P,dtype=np.float64)
    return CameraInfo(
        header=_header(ts,t_ns,frame_id),
        height=int(size[1]),
        width=int(size[0]),
        distortion_model="plumb_bob",
        d=np.zeros(5),
        k=P[:3,:3].reshape(-1).copy(),
        r=np.eye(3).reshape(-1),
        p=P.reshape(-1).copy(),
        binning_x=0,
        binning_y=0,
        roi=Roi(x_offset=0,y_offset=0,height=0,width=0,do_rectify=False),
    )


def write_stereo_bag(out_dir: Path,frames: Iterable[StereoFrame],P1: np.ndarray,P2: np.ndarray,size: tuple[int,int]) -> int:
    from rosbags.rosbag2 import Writer

    ts=_typestore()
    out_dir=Path(out_dir)
    n=0
    with Writer(out_dir,version=8) as w:
        conns={
            "left_image": w.add_connection(TOPICS["left_image"],"sensor_msgs/msg/Image",typestore=ts),
            "right_image": w.add_connection(TOPICS["right_image"],"sensor_msgs/msg/Image",typestore=ts),
            "left_info": w.add_connection(TOPICS["left_info"],"sensor_msgs/msg/CameraInfo",typestore=ts),
            "right_info": w.add_connection(TOPICS["right_info"],"sensor_msgs/msg/CameraInfo",typestore=ts),
        }
        for f in frames:
            right=cv2.cvtColor(f.right_bgr,cv2.COLOR_BGR2GRAY) if f.right_bgr.ndim==3 else f.right_bgr
            msgs={
                "left_info": (camera_info(ts,f.t_ns,LEFT_FRAME,P1,size),"sensor_msgs/msg/CameraInfo"),
                "right_info": (camera_info(ts,f.t_ns,RIGHT_FRAME,P2,size),"sensor_msgs/msg/CameraInfo"),
                "left_image": (_image(ts,f.t_ns,LEFT_FRAME,f.left_bgr),"sensor_msgs/msg/Image"),
                "right_image": (_image(ts,f.t_ns,RIGHT_FRAME,right),"sensor_msgs/msg/Image"),
            }
            for key,(msg,mtype) in msgs.items():
                w.write(conns[key],f.t_ns,ts.serialize_cdr(msg,mtype))
            n += 1
    return n


def rectified_frames(bag_paths: Sequence[Path],rectifier,right_cam: int,stride: int=1) -> Iterator[StereoFrame]:
    from slam_for_ada.dataio.bag_reader import iter_camera_sets

    k=0
    for bag in bag_paths:
        for cam_set in iter_camera_sets(Path(bag),cameras=(0,right_cam)):
            if k % stride==0:
                rp=rectifier.rectify(cam_set)
                yield StereoFrame(cam_set.ref.t_ns,rp.left,rp.right)
            k += 1
