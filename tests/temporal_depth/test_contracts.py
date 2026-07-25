from __future__ import annotations

import pytest
import torch

from temporal_depth import (
    CorrespondenceFrame,
    DepthFrame,
    FrameKey,
    ProviderIdentity,
    StabilizedDepthFrame,
)


def _provider() -> ProviderIdentity:
    return ProviderIdentity(
        name="provider",
        version="1",
        checkpoint_sha256="a" * 64,
        config_sha256="b" * 64,
    )


def _frame(index: int = 0, shot: str = "shot-0") -> FrameKey:
    return FrameKey(
        sequence_id="sequence",
        shot_id=shot,
        frame_index=index,
        timestamp_s=index / 30,
        width=4,
        height=3,
    )


def test_depth_contract_requires_positive_valid_metric_depth() -> None:
    depth = torch.ones((3, 4))
    valid = torch.ones((3, 4), dtype=torch.bool)
    DepthFrame(_frame(), _provider(), depth, valid)

    depth[1, 2] = 0
    with pytest.raises(ValueError, match="strictly positive"):
        DepthFrame(_frame(), _provider(), depth, valid)


def test_correspondence_contract_rejects_cross_shot_pair() -> None:
    flow = torch.zeros((2, 3, 4))
    scalar = torch.zeros((3, 4))
    with pytest.raises(ValueError, match="shot boundary"):
        CorrespondenceFrame(
            target=_frame(0, "a"),
            neighbor=_frame(1, "b"),
            provider=_provider(),
            flow_target_to_neighbor=flow,
            flow_neighbor_to_target=flow,
            cycle_error_px=scalar,
            confidence=torch.ones_like(scalar),
            occlusion_probability=scalar,
            valid=torch.ones_like(scalar, dtype=torch.bool),
        )


def test_stabilized_depth_rejects_support_where_depth_is_invalid() -> None:
    valid = torch.ones((3, 4), dtype=torch.bool)
    valid[0, 0] = False
    support = torch.zeros_like(valid)
    support[0, 0] = True
    with pytest.raises(ValueError, match="Temporal support"):
        StabilizedDepthFrame(
            frame=_frame(),
            provider=_provider(),
            depth_m=torch.ones((3, 4)),
            valid=valid,
            log_inverse_depth_correction=torch.zeros((3, 4)),
            correction_confidence=torch.ones((3, 4)),
            temporal_support=support,
        )
