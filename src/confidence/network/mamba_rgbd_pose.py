"""Compatibility shim for pose model imports.

Pose ownership moved to `pose_ssm`. Keep this re-export so older scripts
and checkpoints can still resolve the type safely.
"""

from pose_ssm.model import MambaRGBDPose, MambaRGBDPoseConfig

__all__ = ["MambaRGBDPose", "MambaRGBDPoseConfig"]
