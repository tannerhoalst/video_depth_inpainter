from typing import Any, cast

import pytest
import torch
from refiner_ssm.losses import SSMLossConfig, _split_m_prev, compute_supervised_losses


def test_static_loss_default_is_disabled():
    cfg = SSMLossConfig()
    assert cfg.lambda_edge_static == pytest.approx(0.05)


def test_split_m_prev_requires_channel_first_layout():
    torch.manual_seed(0)
    m_prev_cf = torch.randn(2, 4, 3, 5, 6)
    u_cf, v_cf, vflag_cf = _split_m_prev(m_prev_cf)
    assert u_cf.shape == (2, 4, 5, 6)
    assert v_cf.shape == (2, 4, 5, 6)
    assert vflag_cf.shape == (2, 4, 5, 6)

    m_prev_cl = m_prev_cf.permute(0, 1, 3, 4, 2).contiguous()
    with pytest.raises(ValueError, match="channel-first layout"):
        _split_m_prev(m_prev_cl)


def test_compute_supervised_losses_skips_zero_weight_terms():
    bsz, time, height, width = 1, 2, 4, 4
    rho_final = torch.zeros(bsz, time, height, width)
    rho_pro = torch.zeros_like(rho_final)
    rho_gt = torch.ones_like(rho_final) * 0.25
    depth_gt = torch.ones_like(rho_final)
    delta_rho_up = torch.zeros(bsz, time, 1, height, width)
    rgb = torch.zeros(bsz, time, 3, height, width)
    c_final = torch.zeros_like(rho_final)

    cfg = SSMLossConfig(
        lambda_temp=0.0,
        lambda_flicker=0.0,
        lambda_anchor=0.0,
        lambda_drift=0.0,
        lambda_smooth=0.0,
        lambda_edge_align=0.0,
        lambda_edge_static=0.0,
    )

    losses = compute_supervised_losses(
        rho_final=rho_final,
        rho_pro=rho_pro,
        rho_gt=rho_gt,
        depth_gt=depth_gt,
        delta_rho_up=delta_rho_up,
        rgb=rgb,
        c_final=c_final,
        m_gt=None,
        m_covis_prev=None,
        m_prev=None,
        b_covis=None,
        err_u=None,
        u_scale=None,
        f_flicker=None,
        r_temporal=None,
        r_temporal_max=None,
        poses=None,
        K=None,
        cfg=cfg,
    )

    assert torch.equal(losses["total"], losses["gt"])
    assert losses["temp"].item() == 0.0
    assert losses["flicker_mc"].item() == 0.0
    assert losses["anchor_total"].item() == 0.0
    assert losses["drift"].item() == 0.0
    assert losses["smooth"].item() == 0.0
    assert losses["dyn_spatial"].item() == 0.0
    assert losses["edge_align"].item() == 0.0
    assert losses["edge_static"].item() == 0.0


def test_compute_supervised_losses_honors_lambda_gt_weight() -> None:
    bsz, time, height, width = 1, 2, 4, 4
    rho_final = torch.zeros(bsz, time, height, width)
    rho_pro = torch.zeros_like(rho_final)
    rho_gt = torch.ones_like(rho_final) * 0.25
    depth_gt = torch.ones_like(rho_final)
    delta_rho_up = torch.zeros(bsz, time, 1, height, width)
    rgb = torch.zeros(bsz, time, 3, height, width)
    c_final = torch.zeros_like(rho_final)

    cfg = SSMLossConfig(
        lambda_gt=0.0,
        lambda_temp=0.0,
        lambda_flicker=0.0,
        lambda_anchor=0.0,
        lambda_drift=0.0,
        lambda_smooth=0.0,
        lambda_edge_align=0.0,
        lambda_edge_static=0.0,
    )

    losses = compute_supervised_losses(
        rho_final=rho_final,
        rho_pro=rho_pro,
        rho_gt=rho_gt,
        depth_gt=depth_gt,
        delta_rho_up=delta_rho_up,
        rgb=rgb,
        c_final=c_final,
        m_gt=None,
        m_covis_prev=None,
        m_prev=None,
        b_covis=None,
        err_u=None,
        u_scale=None,
        f_flicker=None,
        r_temporal=None,
        r_temporal_max=None,
        poses=None,
        K=None,
        cfg=cfg,
    )
    assert float(losses["gt"].item()) > 0.0
    assert losses["total"].item() == pytest.approx(0.0, abs=1e-7)


def test_compute_supervised_losses_requires_temporal_geometry_for_temp():
    bsz, time, height, width = 1, 2, 4, 4
    rho_final = torch.zeros(bsz, time, height, width)
    rho_pro = torch.zeros_like(rho_final)
    rho_gt = torch.zeros_like(rho_final)
    depth_gt = torch.ones_like(rho_final)
    delta_rho_up = torch.zeros(bsz, time, 1, height, width)
    rgb = torch.zeros(bsz, time, 3, height, width)
    c_final = torch.zeros_like(rho_final)
    cfg = SSMLossConfig(
        lambda_temp=1.0,
        lambda_flicker=0.0,
        lambda_anchor=0.0,
        lambda_drift=0.0,
        lambda_smooth=0.0,
        lambda_edge_align=0.0,
        lambda_edge_static=0.0,
    )

    with pytest.raises(ValueError, match="L_temp requires poses and K"):
        _ = compute_supervised_losses(
            rho_final=rho_final,
            rho_pro=rho_pro,
            rho_gt=rho_gt,
            depth_gt=depth_gt,
            delta_rho_up=delta_rho_up,
            rgb=rgb,
            c_final=c_final,
            m_gt=None,
            m_covis_prev=None,
            m_prev=None,
            b_covis=None,
            err_u=None,
            u_scale=None,
            f_flicker=None,
            r_temporal=None,
            r_temporal_max=None,
            poses=None,
            K=None,
            cfg=cfg,
        )


def test_compute_supervised_losses_rejects_multichannel_b_covis() -> None:
    bsz, time, height, width = 1, 2, 4, 4
    rho_final = torch.zeros(bsz, time, height, width)
    rho_pro = torch.zeros_like(rho_final)
    rho_gt = torch.zeros_like(rho_final)
    depth_gt = torch.ones_like(rho_final)
    delta_rho_up = torch.zeros(bsz, time, 1, height, width)
    rgb = torch.zeros(bsz, time, 3, height, width)
    c_final = torch.zeros_like(rho_final)
    b_covis = torch.zeros(bsz, time, 2, height, width)

    cfg = SSMLossConfig(
        lambda_temp=0.0,
        lambda_flicker=0.0,
        lambda_anchor=0.0,
        lambda_drift=0.0,
        lambda_smooth=0.0,
        lambda_edge_align=1.0,
        lambda_edge_static=0.0,
    )

    with pytest.raises(ValueError, match="b_covis must have exactly one channel"):
        _ = compute_supervised_losses(
            rho_final=rho_final,
            rho_pro=rho_pro,
            rho_gt=rho_gt,
            depth_gt=depth_gt,
            delta_rho_up=delta_rho_up,
            rgb=rgb,
            c_final=c_final,
            m_gt=None,
            m_covis_prev=None,
            m_prev=None,
            b_covis=b_covis,
            err_u=None,
            u_scale=None,
            f_flicker=None,
            r_temporal=None,
            r_temporal_max=None,
            poses=None,
            K=None,
            cfg=cfg,
        )


def test_compute_supervised_losses_requires_metric_anchor_confidence() -> None:
    bsz, time, height, width = 1, 2, 4, 4
    rho_final = torch.zeros(bsz, time, height, width)
    rho_pro = torch.zeros_like(rho_final)
    rho_gt = torch.zeros_like(rho_final)
    depth_gt = torch.ones_like(rho_final)
    delta_rho_up = torch.zeros(bsz, time, 1, height, width)
    rgb = torch.zeros(bsz, time, 3, height, width)
    c_final = torch.zeros_like(rho_final)

    cfg = SSMLossConfig(
        lambda_temp=0.0,
        lambda_flicker=0.0,
        lambda_anchor=1.0,
        lambda_drift=0.0,
        lambda_smooth=0.0,
        lambda_edge_align=0.0,
        lambda_edge_static=0.0,
    )

    with pytest.raises(
        ValueError,
        match="L_anchor_frame requires one calibrated metric confidence signal",
    ):
        _ = compute_supervised_losses(
            rho_final=rho_final,
            rho_pro=rho_pro,
            rho_gt=rho_gt,
            depth_gt=depth_gt,
            delta_rho_up=delta_rho_up,
            rgb=rgb,
            c_final=c_final,
            m_gt=None,
            m_covis_prev=None,
            m_prev=None,
            b_covis=None,
            err_u=None,
            u_scale=None,
            f_flicker=None,
            r_temporal=None,
            r_temporal_max=None,
            poses=None,
            K=None,
            cfg=cfg,
        )


@pytest.mark.parametrize(
    ("missing_key", "message"),
    [
        ("err_u", "L_flicker_mc requires err_u"),
        ("u_scale", "L_flicker_mc requires u_scale"),
        ("f_flicker", "L_flicker_mc requires f_flicker"),
    ],
)
def test_compute_supervised_losses_requires_flicker_artifacts(
    missing_key: str,
    message: str,
) -> None:
    bsz, time, height, width = 1, 2, 4, 4
    rho_final = torch.zeros(bsz, time, height, width)
    rho_pro = torch.zeros_like(rho_final)
    rho_gt = torch.zeros_like(rho_final)
    depth_gt = torch.ones_like(rho_final)
    delta_rho_up = torch.zeros(bsz, time, 1, height, width)
    rgb = torch.zeros(bsz, time, 3, height, width)
    c_final = torch.zeros_like(rho_final)

    m_prev = torch.zeros(bsz, time, 3, height, width)
    m_next = torch.zeros(bsz, time, 3, height, width)
    m_prev[:, :, 2] = 1.0
    m_next[:, :, 2] = 1.0
    r_temporal = torch.zeros_like(rho_final)
    r_temporal_max = torch.zeros_like(rho_final)
    err_u = torch.zeros_like(rho_final)
    f_flicker = torch.zeros_like(rho_final)
    u_scale = torch.tensor(1.0)

    kwargs: dict[str, object] = {
        "m_prev": m_prev,
        "m_next": m_next,
        "r_temporal": r_temporal,
        "r_temporal_max": r_temporal_max,
        "err_u": err_u,
        "u_scale": u_scale,
        "f_flicker": f_flicker,
    }
    kwargs[missing_key] = None

    cfg = SSMLossConfig(
        lambda_temp=0.0,
        lambda_flicker=1.0,
        lambda_anchor=0.0,
        lambda_drift=0.0,
        lambda_smooth=0.0,
        lambda_edge_align=0.0,
        lambda_edge_static=0.0,
    )

    with pytest.raises(ValueError, match=message):
        _ = compute_supervised_losses(
            rho_final=rho_final,
            rho_pro=rho_pro,
            rho_gt=rho_gt,
            depth_gt=depth_gt,
            delta_rho_up=delta_rho_up,
            rgb=rgb,
            c_final=c_final,
            m_gt=None,
            m_covis_prev=None,
            b_covis=None,
            poses=None,
            K=None,
            cfg=cfg,
            **cast(dict[str, Any], kwargs),
        )


def test_transition_valid_masks_flicker_term() -> None:
    bsz, time, height, width = 1, 2, 2, 2
    rho_final = torch.ones(bsz, time, height, width)
    rho_final[:, 1] = 2.0
    rho_pro = rho_final.clone()
    rho_gt = rho_final.clone()
    depth_gt = torch.ones_like(rho_final)
    delta_rho_up = torch.zeros(bsz, time, 1, height, width)
    rgb = torch.zeros(bsz, time, 3, height, width)
    c_final = torch.zeros_like(rho_final)

    m_prev = torch.zeros(bsz, time, 3, height, width)
    u = (
        torch.arange(width, dtype=torch.float32)
        .view(1, 1, 1, width)
        .expand(bsz, 1, height, width)
    )
    v = (
        torch.arange(height, dtype=torch.float32)
        .view(1, 1, height, 1)
        .expand(bsz, 1, height, width)
    )
    m_prev[:, 1, 0] = u[:, 0]
    m_prev[:, 1, 1] = v[:, 0]
    m_prev[:, 1, 2] = 1.0
    m_next = torch.zeros_like(m_prev)
    m_next[:, 0, 0] = u[:, 0]
    m_next[:, 0, 1] = v[:, 0]
    m_next[:, 0, 2] = 1.0

    cfg = SSMLossConfig(
        lambda_temp=0.0,
        lambda_flicker=1.0,
        lambda_anchor=0.0,
        lambda_drift=0.0,
        lambda_smooth=0.0,
        lambda_edge_align=0.0,
        lambda_edge_static=0.0,
    )
    kwargs = dict(
        m_gt=torch.ones_like(rho_final),
        m_covis_prev=None,
        m_prev=m_prev,
        m_next=m_next,
        b_covis=torch.zeros_like(rho_final),
        err_u=torch.zeros_like(rho_final),
        u_scale=torch.tensor(1.0),
        f_flicker=torch.zeros_like(rho_final),
        r_temporal=torch.zeros_like(rho_final),
        r_temporal_max=torch.zeros_like(rho_final),
        poses=torch.eye(4).view(1, 1, 4, 4).expand(bsz, time, 4, 4).clone(),
        K=torch.tensor(
            [[[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]]]
        ),
        cfg=cfg,
    )

    losses_unmasked = compute_supervised_losses(
        rho_final=rho_final,
        rho_pro=rho_pro,
        rho_gt=rho_gt,
        depth_gt=depth_gt,
        delta_rho_up=delta_rho_up,
        rgb=rgb,
        c_final=c_final,
        transition_valid=None,
        **kwargs,
    )
    assert float(losses_unmasked["flicker_mc"].item()) > 0.5

    transition_valid = torch.zeros_like(rho_final)
    losses_masked = compute_supervised_losses(
        rho_final=rho_final,
        rho_pro=rho_pro,
        rho_gt=rho_gt,
        depth_gt=depth_gt,
        delta_rho_up=delta_rho_up,
        rgb=rgb,
        c_final=c_final,
        transition_valid=transition_valid,
        **kwargs,
    )
    assert losses_masked["flicker_mc"].item() == pytest.approx(0.0, abs=1e-6)
