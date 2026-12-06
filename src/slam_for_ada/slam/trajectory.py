from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from slam_for_ada.datatypes import Mat4
from slam_for_ada.slam.frames import R_from_quat,invert,make_T,quat_from_R


def _slerp(q0: np.ndarray,q1: np.ndarray,a: float) ->np.ndarray:
    q0,q1=q0 / np.linalg.norm(q0),q1 / np.linalg.norm(q1)
    dot=float(q0 @ q1)
    if dot < 0:
        q1,dot=-q1,-dot
    if dot >0.9995:
        q=q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th=np.arccos(dot)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


@dataclass(frozen=True,eq=False)
class Trajectory:
    t_ns: np.ndarray
    xyz: np.ndarray
    quat: np.ndarray
    source: str=""

    def __post_init__(self) ->None:
        if not (len(self.t_ns) == len(self.xyz) == len(self.quat)):
            raise ValueError("t_ns,xyz and quat must have the same length")
        if len(self.t_ns) < 2:
            raise ValueError("a trajectory needs at least two poses")
        if np.any(np.diff(self.t_ns) <= 0):
            raise ValueError("timestamps must be strictly increasing")

    # ------------------------------------------------------------------ construction------------
    @classmethod
    def from_poses(cls,t_ns,poses: list[Mat4] | np.ndarray,source: str="") ->Trajectory:
        t=np.asarray(t_ns,dtype=np.int64)
        order=np.argsort(t,kind="stable")
        t=t[order]
        keep=np.r_[True,np.diff(t) >0]
        P=[poses[i] for i in order[keep]]
        xyz=np.array([p[:3,3] for p in P])
        quat=np.array([quat_from_R(p[:3,:3]) for p in P])
        return cls(t[keep],xyz,quat,source)

    @classmethod
    def from_tum(cls,path: Path) ->Trajectory:
        arr=np.loadtxt(path,comments="#",ndmin=2)
        if arr.shape[1] != 8:
            raise ValueError(f"{path}: expected 8 columns (t x y z qx qy qz qw),found {arr.shape[1]}")
        t=np.round(arr[:,0] * 1e9).astype(np.int64)
        poses=[make_T(R_from_quat(r[4:8]),r[1:4]) for r in arr]
        return cls.from_poses(t,poses,f"tum:{Path(path).name}")

    @classmethod
    def from_ros2_path(cls,bag_dir: Path,topic: str="/rtabmap/mapPath") ->Trajectory:
        from slam_for_ada.slam.maps import read_last_message

        msg=read_last_message(bag_dir,topic)
        t,poses=[],[]
        for ps in msg.poses:
            st=ps.header.stamp
            p,o=ps.pose.position,ps.pose.orientation
            t.append(int(st.sec) * 1_000_000_000 + int(st.nanosec))
            poses.append(make_T(R_from_quat((o.x,o.y,o.z,o.w)),np.array([p.x,p.y,p.z])))
        return cls.from_poses(t,poses,f"{Path(bag_dir).name}:{topic}")

    @classmethod
    def from_ros2_odometry(cls,bag_dir: Path,topic: str="/rtabmap/odom") ->Trajectory:
        from rosbags.highlevel import AnyReader

        t,poses=[],[]
        with AnyReader([Path(bag_dir)]) as reader:
            conns=[c for c in reader.connections if c.topic == topic]
            if not conns:
                raise ValueError(f"{bag_dir}: no topic {topic}")
            for conn,_,raw in reader.messages(connections=conns):
                m=reader.deserialize(raw,conn.msgtype)
                p,o=m.pose.pose.position,m.pose.pose.orientation
                if not np.isfinite([p.x,p.y,p.z]).all() or (o.x,o.y,o.z,o.w) == (0,0,0,0):
                    continue  # RTAB-Map publishes a null pose when odometry is lost
                t.append(int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec))
                poses.append(make_T(R_from_quat((o.x,o.y,o.z,o.w)),np.array([p.x,p.y,p.z])))
        return cls.from_poses(t,poses,f"{Path(bag_dir).name}:{topic}")

    # ------------------------------------------------------------------ queries--------------
    def __len__(self) ->int:
        return len(self.t_ns)
    def pose(self,i: int) ->Mat4:
        return make_T(R_from_quat(self.quat[i]),self.xyz[i])
    def pose_at(self,t_ns: int,max_gap_s: float=1.5) ->Mat4 | None:
        t=self.t_ns
        tol=int(0.05e9)
        if t_ns < t[0] - tol or t_ns >t[-1] + tol:
            return None
        j=int(np.clip(np.searchsorted(t,t_ns),1,len(t) - 1))
        i=j - 1
        if (t[j] - t[i]) >max_gap_s * 1e9:
            return None
        a=float(np.clip((t_ns - t[i]) / (t[j] - t[i]),0.0,1.0))
        q=_slerp(self.quat[i],self.quat[j],a)
        return make_T(R_from_quat(q),(1 - a) * self.xyz[i] + a * self.xyz[j])

    def path_length(self) ->float:
        return float(np.linalg.norm(np.diff(self.xyz,axis=0),axis=1).sum())
    def duration_s(self) ->float:
        return float((self.t_ns[-1] - self.t_ns[0]) / 1e9)
    def start_end_gap(self) ->float:
        return float(np.linalg.norm(self.xyz[-1] - self.xyz[0]))
    def vertical_extent(self) ->float:
        return float(np.ptp(self.xyz[:,2]))


def densify(optimized: Trajectory,odom: Trajectory,max_gap_s: float=1.5) ->Trajectory:
    corr_t,corr=[],[]
    for i in range(len(optimized)):
        To=odom.pose_at(int(optimized.t_ns[i]),max_gap_s)
        if To is not None:
            corr_t.append(int(optimized.t_ns[i]))
            corr.append(optimized.pose(i) @ invert(To))
    if len(corr) < 2:
        raise ValueError("optimized path and odometry do not overlap in time")
    C=Trajectory.from_poses(corr_t,corr,"correction")
    t_out,poses=[],[]
    for k in range(len(odom)):
        Ck=C.pose_at(int(odom.t_ns[k]),max_gap_s)
        if Ck is not None:
            t_out.append(int(odom.t_ns[k]))
            poses.append(Ck @ odom.pose(k))
    return Trajectory.from_poses(t_out,poses,f"densified({optimized.source},{odom.source})")
