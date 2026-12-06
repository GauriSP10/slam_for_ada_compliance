from __future__ import annotations

import numpy as np
import pytest
from slam_for_ada.slam.frames import make_T
from slam_for_ada.slam.trajectory import Trajectory,densify
from tests.test_slam_frames import rot_x,rot_z


def straight_path(n=11,dt_s=1.0,speed=0.5,yaw=0.0):
    t=(np.arange(n) * dt_s * 1e9).astype(np.int64) + 1_000_000_000
    poses=[make_T(rot_z(yaw),np.array([speed * dt_s * i,0.0,0.0])) for i in range(n)]
    return Trajectory.from_poses(t,poses,"synthetic")

def test_pose_interpolation_and_gaps():
    tr=straight_path()
    mid=tr.pose_at(int(tr.t_ns[2] + 0.5e9))
    assert mid is not None and np.allclose(mid[:3,3],[1.25,0,0])
    assert tr.pose_at(int(tr.t_ns[0] - 1e9)) is None
    assert tr.pose_at(int(tr.t_ns[-1] + 1e9)) is None
    assert straight_path(dt_s=3.0).pose_at(int(1.5e9 + 1e9)) is None

def test_rotation_is_slerped():
    t=np.array([0,1_000_000_000])
    tr=Trajectory.from_poses(t,[make_T(np.eye(3),np.zeros(3)),make_T(rot_z(np.pi/2),np.zeros(3))])
    assert np.allclose(tr.pose_at(500_000_000)[:3,:3],rot_z(np.pi/4),atol=1e-9)

def test_tum_round_trip(tmp_path):
    tr=straight_path(yaw=0.7)
    rows=[[t/1e9,*xyz,*q] for t,xyz,q in zip(tr.t_ns,tr.xyz,tr.quat)]
    f=tmp_path/"poses.txt"
    np.savetxt(f,rows,header="timestamp x y z qx qy qz qw",fmt="%.9f")
    back=Trajectory.from_tum(f)
    assert np.allclose(back.xyz,tr.xyz) and np.allclose(back.pose(3),tr.pose(3),atol=1e-6)

def test_densify_applies_the_loop_closure_correction_between_nodes():
    t=(np.arange(0,10,0.05) * 1e9).astype(np.int64)
    odom=Trajectory.from_poses(t,[make_T(rot_z(0.05 * s),np.array([0.5 * s,0.02 * s**2,0])) for s in t/1e9])
    C=make_T(rot_z(0.3),np.array([1.0,-2.0,0.0]))
    nodes=np.arange(0,len(t),20)
    opt=Trajectory.from_poses(t[nodes],[C @ odom.pose(i) for i in nodes])
    dense=densify(opt,odom)
    assert len(dense) > 150
    k=57
    i=int(np.searchsorted(dense.t_ns,t[k]))
    assert np.allclose(dense.pose(i),C @ odom.pose(k),atol=1e-6)

def test_loop_and_level_checks():
    a=np.linspace(0,2 * np.pi,100)
    t=(np.arange(100) * 1e9).astype(np.int64)
    loop=Trajectory.from_poses(t,[make_T(rot_z(x),np.array([5 * np.cos(x),5 * np.sin(x),0.0])) for x in a])
    assert loop.start_end_gap() < 1e-9 and loop.vertical_extent() == 0
    assert loop.path_length() == pytest.approx(2 * np.pi * 5,rel=1e-3)
