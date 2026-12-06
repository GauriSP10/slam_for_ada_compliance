"""Read RTAB-Map's map products: a point cloud (PLY file or recorded PointCloud2) and the 2D occupancy grid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}  # fmt: skip


def read_ply_xyz(path: Path) -> np.ndarray:
    """(N, 3) float64 vertex positions from an ASCII or binary PLY (e.g. ``rtabmap-export --cloud``)."""
    data = Path(path).read_bytes()
    end = data.find(b"end_header")
    if not data.startswith(b"ply") or end < 0:
        raise ValueError(f"{path}: not a PLY file")
    header = data[:end].decode("ascii", errors="replace").splitlines()
    body_start = data.index(b"\n", end) + 1
    fmt, elements, cur = None, [], None
    for line in header:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "format":
            fmt = tok[1]
        elif tok[0] == "element":
            cur = {"name": tok[1], "count": int(tok[2]), "props": []}
            elements.append(cur)
        elif tok[0] == "property" and cur is not None:
            if tok[1] == "list":
                if cur["name"] == "vertex":
                    raise ValueError("list properties on vertices are not supported")
                cur["props"].append(("list", tok[-1]))
            else:
                cur["props"].append((tok[2], tok[1]))
    if not elements or elements[0]["name"] != "vertex":
        raise ValueError(f"{path}: expected the vertex element first")
    v = elements[0]
    names = [p[0] for p in v["props"]]
    if fmt == "ascii":
        lines = data[body_start:].decode("ascii").split("\n")[: v["count"]]
        arr = np.array([[float(x) for x in ln.split()[: len(names)]] for ln in lines])
        cols = [names.index(c) for c in ("x", "y", "z")]
        return arr[:, cols].astype(np.float64)
    endian = {"binary_little_endian": "<", "binary_big_endian": ">"}.get(fmt or "")
    if endian is None:
        raise ValueError(f"{path}: unsupported PLY format {fmt}")
    dtype = np.dtype([(n, endian + _PLY_TYPES[t]) for n, t in v["props"]])
    rec = np.frombuffer(data, dtype=dtype, count=v["count"], offset=body_start)
    return np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(np.float64)


def read_last_message(bag_dir: Path, topic: str) -> Any:
    """Deserialize the last message on ``topic`` in a ROS 2 (or ROS 1) bag."""
    from rosbags.highlevel import AnyReader

    with AnyReader([Path(bag_dir)]) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        if not conns:
            have = sorted({c.topic for c in reader.connections})
            raise ValueError(f"{bag_dir}: no topic {topic}; topics are {have}")
        last = None
        for conn, _, raw in reader.messages(connections=conns):
            last = (conn, raw)
        if last is None:
            raise ValueError(f"{bag_dir}: topic {topic} has no messages")
        return reader.deserialize(last[1], last[0].msgtype)


_PC2_TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def pointcloud2_xyz(msg: Any) -> np.ndarray:
    """(N, 3) float64 finite points from a sensor_msgs/PointCloud2."""
    fields = {f.name: f for f in msg.fields}
    endian = ">" if msg.is_bigendian else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [endian + _PC2_TYPES[fields[c].datatype] for c in ("x", "y", "z")],
            "offsets": [fields[c].offset for c in ("x", "y", "z")],
            "itemsize": msg.point_step,
        }
    )
    n = msg.width * msg.height
    rec = np.frombuffer(np.asarray(msg.data, dtype=np.uint8).tobytes(), dtype=dtype, count=n)
    pts = np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(np.float64)
    return pts[np.isfinite(pts).all(axis=1)]


def load_cloud(source: Path, topic: str = "/rtabmap/cloud_map") -> np.ndarray:
    """A .ply file, or the last PointCloud2 on ``topic`` in a recorded bag directory."""
    source = Path(source)
    if source.suffix.lower() == ".ply":
        return read_ply_xyz(source)
    return pointcloud2_xyz(read_last_message(source, topic))


@dataclass(frozen=True, eq=False)
class OccupancyGrid:
    """nav_msgs/OccupancyGrid as an array. ``data[row, col]``: -1 unknown, 0 free .. 100 occupied; row 0 is min y."""

    data: np.ndarray
    resolution: float
    origin_xy: tuple[float, float]

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) for matplotlib's imshow(origin='lower')."""
        h, w = self.data.shape
        x0, y0 = self.origin_xy
        return (x0, x0 + w * self.resolution, y0, y0 + h * self.resolution)

    @classmethod
    def from_msg(cls, msg: Any) -> OccupancyGrid:
        info = msg.info
        data = np.asarray(msg.data, dtype=np.int8).reshape(info.height, info.width)
        return cls(data, float(info.resolution), (float(info.origin.position.x), float(info.origin.position.y)))

    @classmethod
    def from_bag(cls, bag_dir: Path, topic: str = "/rtabmap/map") -> OccupancyGrid:
        return cls.from_msg(read_last_message(bag_dir, topic))
