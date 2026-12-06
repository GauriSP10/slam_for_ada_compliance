from __future__ import annotations

import numpy as np
import pytest
from slam_for_ada.datatypes import CameraPair
from tests.helpers import CX,CY,F


def test_stereo_bag_round_trip(tmp_path):
    from rosbags.highlevel import AnyReader

    from slam_for_ada.slam.ros2_bag import TOPICS,StereoFrame,write_stereo_bag

    rng=np.random.default_rng(0)
    frames=[StereoFrame(1_700_000_000_000_000_000 + i * 50_000_000,rng.integers(0,255,(6,8,3),dtype=np.uint8),rng.integers(0,255,(6,8,3),dtype=np.uint8)) for i in range(3)]
    P1=np.array([[F,0,CX,0],[0,F,CY,0],[0,0,1,0]])
    P2=P1.copy()
    P2[0,3]=-F * 0.33
    out=tmp_path / "bag"
    assert write_stereo_bag(out,frames,P1,P2,(8,6)) == 3
    with AnyReader([out]) as r:
        assert {c.topic for c in r.connections} == set(TOPICS.values())
        msgs={}
        for conn,_,raw in r.messages():
            msgs.setdefault(conn.topic,[]).append(r.deserialize(raw,conn.msgtype))
    assert all(len(v) == 3 for v in msgs.values())
    left=msgs[TOPICS["left_image"]][1]
    assert left.encoding == "bgr8" and np.array_equal(np.asarray(left.data).reshape(6,8,3),frames[1].left_bgr)
    assert msgs[TOPICS["right_image"]][0].encoding == "mono8"
    info=msgs[TOPICS["right_info"]][2]
    assert np.allclose(np.asarray(info.p).reshape(3,4),P2) and np.allclose(info.d,0)
    st=left.header.stamp
    assert st.sec * 1_000_000_000 + st.nanosec == frames[1].t_ns


def test_ros1_bags_to_rectified_ros2_bag_with_the_real_calibration(tmp_path):
    from pathlib import Path

    from rosbags.highlevel import AnyReader
    from rosbags.rosbag1 import Writer
    from rosbags.typesys import Stores,get_typestore
    from slam_for_ada.calib.rectify import PairRectifier
    from slam_for_ada.calib.rig import load_rig
    from slam_for_ada.dataio.bag_reader import camera_topic
    from slam_for_ada.slam.ros2_bag import TOPICS,rectified_frames,write_stereo_bag

    rig=load_rig(Path(__file__).resolve().parents[1] / "data" / "calibration" / "cams_calib.yaml")
    ts=get_typestore(Stores.ROS1_NOETIC)
    Image,Header,Time=ts.types["sensor_msgs/msg/Image"],ts.types["std_msgs/msg/Header"],ts.types["builtin_interfaces/msg/Time"]
    ros1=tmp_path / "2023-03-14-00-00-00_99.bag"
    rng=np.random.default_rng(0)
    t0=1_678_810_000_000_000_000
    with Writer(ros1) as w:
        conns={c: w.add_connection(camera_topic(c),"sensor_msgs/msg/Image",typestore=ts) for c in (0,2)}
        for i in range(4):
            for c in (0,2):
                t=t0 + i * 50_000_000 + c * 400_000
                img=rng.integers(0,255,(540,720,3),dtype=np.uint8)
                msg=Image(header=Header(seq=i,stamp=Time(sec=t // 1_000_000_000,nanosec=t % 1_000_000_000),frame_id=f"cam{c}"),
                            height=540,width=720,encoding="bgr8",is_bigendian=0,step=720 * 3,data=img.reshape(-1))
                w.write(conns[c],t,ts.serialize_ros1(msg,"sensor_msgs/msg/Image"))
    rect=PairRectifier(rig,CameraPair(0,2))
    assert rect.baseline_m == pytest.approx(0.33,abs=0.01)
    out=tmp_path / "ros2"
    assert write_stereo_bag(out,rectified_frames([ros1],rect,2,stride=2),rect.P1,rect.P2,rect.size) == 2
    with AnyReader([out]) as r:
        infos=[r.deserialize(raw,c.msgtype) for c,_,raw in r.messages() if c.topic == TOPICS["right_info"]]
        stamps=[r.deserialize(raw,c.msgtype).header.stamp for c,_,raw in r.messages() if c.topic == TOPICS["left_image"]]
    p=np.asarray(infos[0].p).reshape(3,4)
    assert -p[0,3] / p[0,0] == pytest.approx(rect.baseline_m)
    assert [s.sec * 1_000_000_000 + s.nanosec for s in stamps] == [t0,t0 + 100_000_000]
