# refiner_ssm_state_plumbing.md

Implementation contract for overlap-window bidirectional state handling.

## Scope
- Keep overlap-window inference deterministic.
- Prevent cross-window state leakage.
- Verify center-valid agreement between one-shot and overlap execution.

## Required behavior
1) Wrapper strategy
- Keep core VideoMamba kernels unchanged.
- Use a wrapper (`BiVideoMambaBlock`) with separate forward/backward temporal streams.

2) Window-local state
- Initialize forward/backward states at every window boundary.
- Do not carry `state_fwd/state_bwd` across overlap windows.

3) Backward stream handling
- Reverse token time order.
- Run backward temporal core.
- Unreverse outputs before gated fusion.

4) Determinism checks
- Use explicit state initialization (zero or fixed learned query).
- Enforce deterministic overlap blending weights.

## Validation
- Script: `scripts/refiner_ssm/check_ssm_streaming_determinism.py`
- Acceptance criterion:
  - center-valid outputs from overlap mode must match one-shot mode within tolerance.
  - boundary disagreement is expected and not a failure criterion.
