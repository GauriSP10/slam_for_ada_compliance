from __future__ import annotations

import numpy as np

from slam_for_ada.datatypes import Mat3,Mat4,Plane3D,Vec3


def make_T(R: Mat3,t: Vec3) -> Mat4:
    T=np.eye(4)
    T[:3,:3],T[:3,3]=R,t
    return T


def invert(T: Mat4) -> Mat4:
    R,t=T[:3,:3],T[:3,3]
    return make_T(R.T,-R.T @ t)


def apply(T: Mat4,points: np.ndarray) -> np.ndarray:
    p=np.asarray(points,dtype=np.float64)
    return p @ T[:3,:3].T + T[:3,3]


def base_from_floor(floor: Plane3D) -> Mat4:

    n=np.asarray(floor.normal,dtype=np.float64)
    fwd=np.array([0.0,0.0,1.0])  # cam0 optical axis
    x=fwd-(fwd @ n)*n
    if np.linalg.norm(x) < 1e-6:
        raise ValueError("camera looks straight down at the floor; forward direction is undefined")
    x /= np.linalg.norm(x)
    y=np.cross(n,x)
    R_cam_base=np.column_stack([x,y,n])  # base axes expressed in cam0
    origin_cam=-floor.d*n  # foot of the camera centre on the floor
    return invert(make_T(R_cam_base,origin_cam))


def rect_from_cam0(R1: Mat3) -> Mat4:
    return make_T(np.asarray(R1,dtype=np.float64),np.zeros(3))


def quat_from_R(R: Mat3) -> tuple[float,float,float,float]:
    m=np.asarray(R,dtype=np.float64)
    tr=np.trace(m)
    if tr > 0:
        s=2.0*np.sqrt(tr + 1.0)
        w,x,y,z=0.25*s,(m[2,1]-m[1,2])/s,(m[0,2]-m[2,0])/s,(m[1,0]-m[0,1])/s
    else:
        i=int(np.argmax(np.diag(m)))
        j,k=(i + 1) % 3,(i + 2) % 3
        s=2.0*np.sqrt(1.0 + m[i,i]-m[j,j]-m[k,k])
        q=np.empty(3)
        q[i]=0.25*s
        q[j]=(m[j,i] + m[i,j])/s
        q[k]=(m[k,i] + m[i,k])/s
        w=(m[k,j]-m[j,k])/s
        x,y,z=q
    q=np.array([x,y,z,w])
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q=-q
    return float(q[0]),float(q[1]),float(q[2]),float(q[3])


def R_from_quat(q) -> Mat3:
    x,y,z,w=(float(v) for v in q)
    n=np.sqrt(x*x + y*y + z*z + w*w)
    x,y,z,w=x/n,y/n,z/n,w/n
    return np.array(
        [
            [1-2*(y*y + z*z),2*(x*y-z*w),2*(x*z + y*w)],[2*(x*y + z*w),1-2*(x*x + z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z + x*w),1-2*(x*x + y*y)],
        ]
    )


def static_tf_command(T_parent_child: Mat4,parent: str,child: str) -> str:
    x,y,z=T_parent_child[:3,3]
    qx,qy,qz,qw=quat_from_R(T_parent_child[:3,:3])
    return (
        "ros2 run tf2_ros static_transform_publisher "
        f"--x {x:.6f} --y {y:.6f} --z {z:.6f} --qx {qx:.9f} --qy {qy:.9f} --qz {qz:.9f} --qw {qw:.9f} "
        f"--frame-id {parent} --child-frame-id {child}"
    )
