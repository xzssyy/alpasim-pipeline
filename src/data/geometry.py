"""Rig and camera transforms with interpolation on the recording clock."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

if TYPE_CHECKING:
    from .schema import Pose

# The raw body axes are right, forward, up. The rig axes are forward, left, up.
RFU_TO_FLU = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def transform(rotation, translation) -> np.ndarray:
    """Build a homogeneous transform for column vectors."""
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def camera_to_rig(rotation, translation) -> np.ndarray:
    """Invert the source body-to-camera calibration, preserving camera RDF axes."""
    r = np.asarray(rotation, dtype=float).reshape(3, 3)
    t = np.asarray(translation, dtype=float).reshape(3)
    if (
        not np.isfinite(r).all()
        or not np.isfinite(t).all()
        or np.linalg.norm(r @ r.T - np.eye(3)) >= 1e-3
        or np.linalg.det(r) <= 0
    ):
        raise ValueError("Invalid camera rotation or translation")
    # Remove small rounding errors only after checking the input rotation.
    inverse = RFU_TO_FLU @ Rotation.from_matrix(r).as_matrix().T
    return transform(inverse, -inverse @ t)


def cuboid_to_world(region, rig_to_world) -> np.ndarray:
    """Map an RFU box into local world coordinates. Yaw is clockwise from forward."""
    values = np.asarray(region, dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all() or min(values[3:6]) <= 0:
        raise ValueError("Invalid box region or nonpositive size")
    rig = np.asarray(rig_to_world, dtype=float)
    center = rig[:3, :3] @ RFU_TO_FLU @ values[:3] + rig[:3, 3]
    rot = Rotation.from_matrix(rig[:3, :3]) * Rotation.from_euler("z", -values[6])
    return np.r_[center, values[3:6], rot.as_euler("xyz")]


class PoseTimeline:
    """Use the first selected reference frame as the local world origin."""

    def __init__(self, poses: list[Pose], origin_us: int):
        if not poses:
            raise ValueError("No source poses")
        self.times = np.array([p.timestamp_us for p in poses], dtype=np.int64)
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("Pose timestamps must increase strictly")
        self.positions = np.array([p.position for p in poses], dtype=float)
        if not np.isfinite(self.positions).all():
            raise ValueError("Nonfinite pose position")
        self.rotations = Rotation.from_quat([p.quaternion_xyzw for p in poses])
        # Slerp operates on relative times to avoid losing precision at epoch scale.
        self._rotation_at = (
            Slerp(self.times - self.times[0], self.rotations) if len(poses) > 1 else None
        )
        rotation, self.origin = self._raw(origin_us)
        self.to_local = RFU_TO_FLU @ rotation.T

    def _raw(self, t_us: int):
        first, last = self.times[0], self.times[-1]
        if not isinstance(t_us, (int, np.integer)) or not first <= t_us <= last:
            raise ValueError(f"Timestamp {t_us} us outside pose coverage [{first}, {last}] us")
        if self._rotation_at is None:
            return self.rotations[0].as_matrix(), self.positions[0]
        rotation = self._rotation_at(t_us - first).as_matrix()
        position = np.array([np.interp(t_us, self.times, values) for values in self.positions.T])
        return rotation, position

    def pose_at(self, t_us: int) -> np.ndarray:
        """Return the FLU rig-to-local-world transform without extrapolation."""
        r, p = self._raw(t_us)
        return transform(self.to_local @ r @ RFU_TO_FLU.T, self.to_local @ (p - self.origin))
