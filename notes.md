You are working in /mnt/vrdata/ml-depth-pro (workspace-write, no network).
  Implement Mode B streaming training with persistent per‑trajectory SSM state
  across batches (required in docs/ssm_todo.md). Keep Mode A as debug‑only (do not
  remove it).

  Context:

  - SSM model in src/ssm/model.py accepts ssm_state for streaming.
  - Dataset in src/ssm/data.py returns clips; training helpers in src/ssm/
    training.py; training script in scripts/ssm/train_ssm_refiner.py.
  - Runtime streaming exists in src/ssm/runtime.py, but training does not carry
    state across batches.
  - We do NOT want automatic inference; use explicit flags.

  Task goals:

  1. Persistent state per sequence across batches, keyed by trajectory/sequence id.
  2. Chunked streaming: iterate frames in order, chunk size T_chunk with overlap
     T_overlap.
  3. State hygiene:
      - detach state between chunks (truncated BPTT)
      - reset state on trajectory boundary or discontinuity
      - optional periodic state decay (e.g., every 256 frames)
  4. Never mix state across unrelated sequences.

  Implementation ideas:

  - Add a streaming dataset or sampler that yields ordered chunks and includes a
    stable sequence_id (and optionally frame_start/frame_end) per sample. See src/
    confidence/data/multi_sampler.py for inspiration.
  - Keep a state dict keyed by sequence_id in the training loop.
  - Ensure batch handling is defined: either (a) batches contain a single
    sequence_id, or (b) loop per sample and update state dict accordingly.
  - Update scripts/ssm/train_ssm_refiner.py so --streaming uses persistent state
    across batches (not just chunked inference within a batch).
  - Keep overlap consistency loss (loss_overlap) for consecutive chunks from the
    same sequence.

  Constraints:

  - No network access or downloads.
  - Keep changes localized; don’t break current non‑streaming training.
  - Preserve existing CLI flags; add minimal new flags if needed (--state-decay,
    --state-decay-interval, --streaming-state, --debug-windowed).

  Deliverables:

  - Code changes implementing persistent ssm_state across batches.
  - Update any relevant docstrings/comments if needed.
  - No new training loops beyond what’s required; focus on state plumbing and
    dataloader/sampler behavior.