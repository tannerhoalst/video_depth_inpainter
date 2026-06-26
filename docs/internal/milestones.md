# Milestones

## Milestone 1: Teacher-Geometry Closed-World Baseline

### Why This Milestone Exists

You want to prove the core depth-temporal logic works when geometry is not the bottleneck.

If you cannot reduce flicker without drift/ghosting when you have:

- GT poses
- GT intrinsics
- GT depth (for labels)

then the issue is inside:

- your warp operators / validity rules
- masked reductions / pooling
- loss wiring / weight schedules
- refiner architecture / windowing / blending

...and it is better to find that now.

### What Is "Teacher Geometry" Exactly?

In Milestone 1:

- Use TartanAir v2 `K.npy` and `poses.npy` everywhere geometry is required.
- Use GT depth only for labels and GT correspondence maps (Phase 3 + Phase 4).
- Use Depth Pro depth (and its inverse depth/gradients) as input to both ConfidenceNet and Refiner, exactly like runtime.

So: features are realistic (DepthPro), but supervision + warps are perfect (GT).

### Deliverable A: Warp Ops + Validity + Masked Reductions (Foundation)

Implement (or lock down) these functions first, because every later module depends on them.

#### Warp Operators

- `warp_depth_to_target_forward_splat_zbuf(D_src, T_src->t, K) -> (D_t, valid_t)`
- `warp_invdepth_to_target_forward_splat_zbuf(rho_src, ...) -> (rho_t, valid_t)` (via depth)
- `warp_invdepth_pull_train(rho_src, D_ref_t, T_t->src, K) -> (rho_pull, valid_pull)` (`grid_sample`)

#### Directional Validity Masks

You have multiple "valid" definitions (depth warp validity, image warp validity, GT covisibility).  
In Milestone 1, make rules explicit and consistent:

- For labels (Phase 4): use GT covisibility (`M_prev.vflag`, `M_next.vflag`), not warp validity.
- For MC features (Phase 3.5): use warp validity from DepthPro + GT pose, and keep invalid fill explicit.
- For Refiner training losses using GT maps: use GT `vflag` + in-bounds (optionally AND with pull-warp validity).

#### Masked Reductions (Min/Max)

Implement `masked_min(values=[a,b], masks=[ma,mb], fill=0)` and the equivalent max function.  
The contract is good; the key is to unit test it early.

#### Critical Addition: Validity-Aware Downsampling

Any tensor produced with sentinel `fill=0` must be downsampled with its mask, not plain average pooling.

Canonical form:

```text
x_low = sum(valid * x) / (sum(valid) + eps)
valid_low = (sum(valid) > 0) or maxpool(valid)
```

This applies to:

- `r_temporal`, `r_temporal_max`
- Reduced error maps (like `E_u_bi` if downsampled)
- Disagreement channels

If you average-pool a sentinel-filled map directly, you create fake low error.

### Deliverable B: Label Generation With GT (ConfidenceNet)

This is your Phase 4 pipeline, but the Milestone 1 framing adds practical requirements.

#### Save Debug Overlays for a Small Fixed Set of Sequences

- `covis_prev/next` target vs prediction
- `E_u` map, `valid_temporal`, and corresponding projections
- boundary target vs prediction
- distributional head outputs: `mu_u`, `sigma_u`, and derived `p_safe`

#### Make Labels Deterministic

Given fixed seeds and no augmentations, label generation should be byte-identical across runs.

If label generation is not deterministic, calibration comparisons get messy.

#### Exit Criteria for Labels

- `valid_prev`, `valid_next` are not empty and not all ones (both should vary)
- `E_u` has expected distribution (not all near 0 and not all clipped to `E_u_max`)
- On a few sequences, visually confirm:
  - disocclusions: prev invalid / next valid (and vice versa) behave correctly
  - thin structures: `vflag` behaves plausibly
  - boundaries align with depth edges

### Deliverable C: Train ConfidenceNet + Post-Hoc Calibration

This is the first model milestone, but still closed-world.

#### Training

- Use GT pose-derived MC features (optionally keep pose-noise mixture off for pure baseline)
- Use default loss weights and Student-t NLL heads

#### Calibration

Do this early in Milestone 1; it is not optional downstream:

- calibrate (`mu_u`, `sigma_u`) by optimizing NLL on validation
- calibrate (`mu_m`, `sigma_m`) similarly
- optionally isotonic-map covis logits if overconfidence appears

#### Exit Criteria

- `p_safe(delta_u_tol)` reliability is reasonable (monotonic, not wildly overconfident)
- `e_u_risk(q)` reaches approximate coverage on validation (for example, `q=0.90` covers about 90% of valid pixels)
- covis head has good precision on occlusion regions (more important than raw accuracy)
- support map is not copying texture and not collapsing to zero everywhere

#### Failure Signatures

- `sigma_u` blows up everywhere: anti-cheating regularizer too weak, or labels too inconsistent
- `p_safe` overconfident in invalid regions: invalid-default handling is leaking (often a pooling issue)
- covis maps look like edge detectors: boundary weighting too strong or smoothness too high

### Deliverable D: Train Refiner With Teacher Geometry + Overlap-Window Inference

This validates whether the system reduces flicker without breaking scale.

In Milestone 1, Refiner has:

- DepthPro depth inputs
- ConfidenceNet outputs (trained + calibrated)
- GT correspondences (`M_prev` / `M_next`) for training losses (flicker/edge stability)
- GT poses/intrinsics for warps used during training (if needed)

#### Key Runtime-Like Behaviors to Implement Now

- overlapping windows
- forward state carry + backward reset
- deterministic blending weights
- center-valid export policy (do not judge quality on warmup frames)

#### Exit Criteria (Major)

You want all of these at once:

- Flicker reduction:
  - temporal stability metric improves vs Depth Pro
  - visibly less shimmer/boiling
- No ghosting:
  - dynamic objects do not leave trails
  - occlusion boundaries do not smear
- No drift / no breathing:
  - drift statistic stays bounded
  - scale does not oscillate in static regions
- No regression in high-support areas:
  - where support is high, `|rho_final - rho_pro|` stays small on average
  - corrections happen primarily where ConfidenceNet marks DepthPro as less reliable

If these do not hold under GT geometry, common causes are:

- incorrect validity use
- pooling mismatch (sentinels averaged)
- overly aggressive temporal losses
- weak anchoring / anchor floor too low
- overlap-state semantics wrong

## Milestone 2: Stress Test With Pose Noise + Intrinsics Perturbations

### Why This Matters

This milestone is your simulated-wildness check: keep GT supervision, but inject realistic geometry failure modes to verify:

- ConfidenceNet uncertainty behaves sensibly
- Refiner stays conservative instead of hallucinating corrections

This is where you validate the do-no-harm posture under geometry degradation.
