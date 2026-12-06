from __future__ import annotations
import numpy as np
import pytest
from slam_for_ada.slam.maps import OccupancyGrid,load_cloud,read_ply_xyz
from slam_for_ada.slam.trajectory import Trajectory
from tests.test_slam_trajectory import straight_path


def _write_rtabmap_like_bag(path,tr: Trajectory,cloud: np.ndarray):
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores,get_typestore

    ts=get_typestore(Stores.ROS2_JAZZY)
    T=ts.types
    Time,Header=T["builtin_interfaces/msg/Time"],T["std_msgs/msg/Header"]
    Point,Quat,Pose=T["geometry_msgs/msg/Point"],T["geometry_msgs/msg/Quaternion"],T["geometry_msgs/msg/Pose"]

    def hdr(t,frame="map"):
        return Header(stamp=Time(sec=int(t // 1_000_000_000),nanosec=int(t % 1_000_000_000)),frame_id=frame)

    def pose(i):
        x,y,z=tr.xyz[i]
        qx,qy,qz,qw=tr.quat[i]
        return Pose(position=Point(x=x,y=y,z=z),orientation=Quat(x=qx,y=qy,z=qz,w=qw))

    with Writer(path,version=8) as w:
        cp=w.add_connection("/rtabmap/mapPath","nav_msgs/msg/Path",typestore=ts)
        co=w.add_connection("/rtabmap/odom","nav_msgs/msg/Odometry",typestore=ts)
        cc=w.add_connection("/rtabmap/cloud_map","sensor_msgs/msg/PointCloud2",typestore=ts)
        cg=w.add_connection("/rtabmap/map","nav_msgs/msg/OccupancyGrid",typestore=ts)
        PS,Path_=T["geometry_msgs/msg/PoseStamped"],T["nav_msgs/msg/Path"]
        PWC,TWC,Tw,V3=(T[k] for k in ("geometry_msgs/msg/PoseWithCovariance","geometry_msgs/msg/TwistWithCovariance","geometry_msgs/msg/Twist","geometry_msgs/msg/Vector3"))
        for i,t in enumerate(tr.t_ns):
            od=T["nav_msgs/msg/Odometry"](
                header=hdr(t,"odom"),child_frame_id="base_link",pose=PWC(pose=pose(i),covariance=np.zeros(36)),
                twist=TWC(twist=Tw(linear=V3(x=0,y=0,z=0),angular=V3(x=0,y=0,z=0)),covariance=np.zeros(36)),
            )
            w.write(co,int(t),ts.serialize_cdr(od,"nav_msgs/msg/Odometry"))
        for upto in (3,len(tr)):
            p=Path_(header=hdr(tr.t_ns[-1]),poses=[PS(header=hdr(tr.t_ns[i]),pose=pose(i)) for i in range(upto)])
            w.write(cp,int(tr.t_ns[upto - 1]),ts.serialize_cdr(p,"nav_msgs/msg/Path"))
        PF=T["sensor_msgs/msg/PointField"]
        data=cloud.astype(np.float32).tobytes()
        pc=T["sensor_msgs/msg/PointCloud2"](
            header=hdr(tr.t_ns[-1]),height=1,width=len(cloud),
            fields=[PF(name=n,offset=4 * k,datatype=7,count=1) for k,n in enumerate("xyz")],
            is_bigendian=False,point_step=12,row_step=12 * len(cloud),data=np.frombuffer(data,np.uint8),is_dense=True,
        )
        w.write(cc,int(tr.t_ns[-1]),ts.serialize_cdr(pc,"sensor_msgs/msg/PointCloud2"))
        info=T["nav_msgs/msg/MapMetaData"](
            map_load_time=Time(sec=0,nanosec=0),resolution=0.05,width=4,height=3,
            origin=Pose(position=Point(x=-1.0,y=-2.0,z=0),orientation=Quat(x=0,y=0,z=0,w=1)),
        )
        grid=np.array([[-1,0,100,0],[0,0,0,0],[100,100,-1,0]],dtype=np.int8)
        og=T["nav_msgs/msg/OccupancyGrid"](header=hdr(tr.t_ns[-1]),info=info,data=grid.reshape(-1))
        w.write(cg,int(tr.t_ns[-1]),ts.serialize_cdr(og,"nav_msgs/msg/OccupancyGrid"))


def test_reads_rtabmap_recording(tmp_path):
    tr=straight_path(yaw=0.4)
    cloud=np.random.default_rng(1).normal(size=(50,3))
    _write_rtabmap_like_bag(tmp_path / "rec",tr,cloud)
    path=Trajectory.from_ros2_path(tmp_path / "rec")
    assert len(path) == len(tr) and np.allclose(path.pose(5),tr.pose(5),atol=1e-6)
    odom=Trajectory.from_ros2_odometry(tmp_path / "rec")
    assert np.allclose(odom.xyz,tr.xyz)
    assert np.allclose(load_cloud(tmp_path / "rec"),cloud.astype(np.float32),atol=1e-6)
    g=OccupancyGrid.from_bag(tmp_path / "rec")
    assert g.data.shape == (3,4) and g.data[0,2] == 100 and g.extent == pytest.approx((-1.0,-0.8,-2.0,-1.85))


@pytest.mark.parametrize("binary",[True,False])
def test_ply_reader(tmp_path,binary):
    pts=np.array([[0.0,1.0,2.0],[3.5,-1.25,0.5]])
    rgb=np.array([[255,0,0],[0,255,0]],dtype=np.uint8)
    head=(
        "ply\nformat {} 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "element face 0\nproperty list uchar int vertex_indices\nend_header\n"
    )
    f=tmp_path / "c.ply"
    if binary:
        rec=np.zeros(2,dtype=[("x","<f4"),("y","<f4"),("z","<f4"),("r","u1"),("g","u1"),("b","u1")])
        rec["x"],rec["y"],rec["z"]=pts.T
        rec["r"],rec["g"],rec["b"]=rgb.T
        f.write_bytes(head.format("binary_little_endian").encode() + rec.tobytes())
    else:
        body="".join(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n" for p,c in zip(pts,rgb))
        f.write_text(head.format("ascii") + body)
    assert np.allclose(read_ply_xyz(f),pts)
