import torch

from ssm.losses import SSMLossConfig, _split_m_prev, compute_supervised_losses


def test_split_m_prev_supports_channel_first_and_last():
    torch.manual_seed(0)
    m_prev_cf = torch.randn(2, 4, 3, 5, 6)
    u_cf, v_cf, vflag_cf = _split_m_prev(m_prev_cf)

    m_prev_cl = m_prev_cf.permute(0, 1, 3, 4, 2).contiguous()
    u_cl, v_cl, vflag_cl = _split_m_prev(m_prev_cl)

    torch.testing.assert_close(u_cf, u_cl, rtol=0.0, atol=0.0)
    torch.testing.assert_close(v_cf, v_cl, rtol=0.0, atol=0.0)
    torch.testing.assert_close(vflag_cf, vflag_cl, rtol=0.0, atol=0.0)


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
        lambda_res_gate=0.0,
        lambda_drift=0.0,
        lambda_smooth=0.0,
        lambda_edge_align=0.0,
        lambda_edge_static=0.0,
        lambda_static=0.0,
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
        r_warp_raw_low=None,
        poses=None,
        K=None,
        cfg=cfg,
    )

    assert torch.equal(losses["total"], losses["gt"])
    assert losses["temp"].item() == 0.0
    assert losses["flicker_mc"].item() == 0.0
    assert losses["anchor"].item() == 0.0
    assert losses["res_gate"].item() == 0.0
    assert losses["drift"].item() == 0.0
    assert losses["smooth"].item() == 0.0
    assert losses["edge_align"].item() == 0.0
    assert losses["edge_static"].item() == 0.0
    assert losses["static"].item() == 0.0

