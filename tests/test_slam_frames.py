from __future__ import annotations

import numpy as np
import pytest

from slam_for_ada.datatypes import Plane3D
from slam_for_ada.slam.frames import (
    R_from_quat,
    apply,
    base_from_floor,
    invert,
    make_T,
    quat_from_R,
    rect_from_cam0,
    static_tf_command,
)

HEIGHT=1.27
PITCH=np.deg2rad(10.0)


def rot_x(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])


def rot_z(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])

R_BASE_CAM_LEVEL=np.array([[0,0,1],[-1,0,0],[0,-1,0]],dtype=float)
R_BASE_CAM=R_BASE_CAM_LEVEL @ rot_x(-PITCH)
T_BASE_CAM0=make_T(R_BASE_CAM,np.array([0.0,0.0,HEIGHT]))


def floor_in_cam(T_base_cam0=T_BASE_CAM0) -> Plane3D:
    T_cam_base=invert(T_base_cam0)
    n=T_cam_base[:3,:3] @ np.array([0.0,0.0,1.0])
    p0=apply(T_cam_base,np.zeros(3))
    return Plane3D(n,float(-n @ p0),1000,0.9,0.01)


def test_base_from_floor_recovers_the_rig_mount():
    floor=floor_in_cam()
    assert floor.d == pytest.approx(HEIGHT)  # the plane's offset is the camera height
    T=base_from_floor(floor)
    assert np.allclose(T,T_BASE_CAM0,atol=1e-9)


def test_floor_points_land_at_height_zero_and_the_camera_at_its_height():
    T=base_from_floor(floor_in_cam())
    floor_base=np.array([[2.0,0.5,0.0],[5.0,-1.0,0.0],[9.0,3.0,0.0]])
    floor_cam=apply(invert(T_BASE_CAM0),floor_base)
    assert np.allclose(apply(T,floor_cam),floor_base,atol=1e-9)
    assert np.allclose(apply(T,np.zeros(3)),[0,0,HEIGHT])


def test_a_camera_rolled_sideways_still_gives_a_level_base():
    roll=np.array([[np.cos(0.087),-np.sin(0.087),0],[np.sin(0.087),np.cos(0.087),0],[0,0,1]])
    T_true=make_T(R_BASE_CAM @ roll,np.array([0.0,0.0,HEIGHT]))
    T=base_from_floor(floor_in_cam(T_true))
    up_in_base=T[:3,:3] @ (invert(T_true)[:3,:3] @ np.array([0.0,0.0,1.0]))
    assert np.allclose(up_in_base,[0,0,1],atol=1e-9)
    assert apply(T,np.zeros(3))[2] == pytest.approx(HEIGHT)


def test_camera_looking_straight_down_is_rejected():
    floor=Plane3D(np.array([0.0,0.0,-1.0]),HEIGHT,1000,0.9,0.01)
    with pytest.raises(ValueError,match="straight down"):
        base_from_floor(floor)


def test_quaternion_round_trip_and_tf_command():
    for R in (np.eye(3),rot_z(2.5),rot_x(-1.2) @ rot_z(0.3),R_BASE_CAM):
        assert np.allclose(R_from_quat(quat_from_R(R)),R,atol=1e-9)
    cmd=static_tf_command(T_BASE_CAM0,"base_link","cam0")
    assert "--frame-id base_link --child-frame-id cam0" in cmd and f"--z {HEIGHT:.6f}" in cmd


def test_rectification_frame_is_a_pure_rotation():
    R1=rot_x(0.01) @ rot_z(-0.02)
    T=rect_from_cam0(R1)
    p=np.array([0.3,-0.2,4.0])
    assert np.allclose(apply(invert(T),apply(T,p)),p)
    assert np.allclose(T[:3,3],0)
