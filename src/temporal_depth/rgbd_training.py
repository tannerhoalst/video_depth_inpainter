"""Train RGB-D window weights with geometry confined to the supervision path."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from filelock import FileLock
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .correspondence import temporal_log_depth_changes
from .dataset import TemporalWindowDataset, TemporalWindowDatasetConfig
from .manifest import load_prepared_camera, load_training_manifest_snapshot
from .prior import _depth_boundary_mask
from .rgbd_smoother import (
    RGBD_CHECKPOINT_SCHEMA,
    SYMMETRIC_CHECKPOINT_SCHEMA,
    RGBDWindowSmoother,
    same_pixel_depth_average,
)
from .training import _atomic_json_save, _atomic_torch_save

METRICS = ("log_depth", "edge_inverse_depth", "temporal")
CONTROLS = ("raw", "ema", "rgb_average", "learned")


@dataclass(frozen=True)
class RGBDTrainingConfig:
    manifest: Path
    prepared_root: Path
    output_dir: Path
    epochs: int = 4
    crop_height: int = 256
    crop_width: int = 384
    learning_rate: float = 0.0002
    seed: int = 17
    device: str = "cuda"
    symmetric_depth_weights: bool = False

    def __post_init__(self) -> None:
        if type(self.symmetric_depth_weights) is not bool:
            raise ValueError("symmetric_depth_weights must be a boolean.")
        if self.epochs < 1 or not 0 < self.learning_rate < 1:
            raise ValueError("Expected positive epochs and a learning rate between zero and one.")


def _predict_pair(model: RGBDWindowSmoother, batch: dict[str, Tensor], method: str) -> Tensor:
    predictions = []
    for start in (0, 1):
        frames = slice(start, start + model.window_size)
        depth = batch["raw_depth_m"][:, frames]
        valid = batch["raw_depth_valid"][:, frames]
        if method == "raw":
            prediction = depth[:, 2]
        elif method == "ema":
            prediction = same_pixel_depth_average(depth, valid, 2)
        else:
            prediction = model(batch["rgb"][:, frames], depth, valid, learned=method == "learned")
        predictions.append(prediction)
    return torch.stack(predictions, dim=1)


def _errors(pred: Tensor, batch: dict[str, Tensor], *, training: bool) -> tuple[Tensor, Tensor]:
    gt = batch["ground_truth_depth_m"][:, 2:4]
    valid = batch["ground_truth_valid"][:, 2:4] & batch["raw_depth_valid"][:, 2:4]
    changes, matched = temporal_log_depth_changes(
        torch.stack((pred[:, 0], gt[:, 0]), dim=1),
        torch.stack((pred[:, 1], gt[:, 1]), dim=1),
        valid[:, 0],
        valid[:, 1],
        batch["label_flow"],
        batch["label_visible"],
    )
    temporal_error = (changes[:, 0] - changes[:, 1]).abs()
    # Count every center frame once during ordered validation, including the last in each shot.
    spatial = valid.clone()
    if not training:
        spatial[:, 1] &= batch["last_pair"][:, None, None]
    gt = torch.where(valid, gt, 1.0)
    pred = torch.where(valid, pred, 1.0)
    edges = _depth_boundary_mask(-gt.log(), spatial, threshold=0.05, dilation_px=1) & spatial
    dtype = torch.float32 if training else torch.float64
    terms = (
        ((pred.log() - gt.log()).abs(), spatial),
        ((pred.reciprocal() - gt.reciprocal()).abs(), edges),
        (temporal_error, matched),
    )
    total = torch.stack([torch.where(mask, error, 0).sum(dtype=dtype) for error, mask in terms])
    count = torch.stack([mask.sum() for _, mask in terms])
    return total, count


@torch.inference_mode()
def _validate(
    model: RGBDWindowSmoother, loader: DataLoader, device: str
) -> dict[str, dict[str, float]]:
    model.eval()
    totals = torch.zeros(len(CONTROLS), len(METRICS), dtype=torch.float64, device=device)
    counts = torch.zeros_like(totals)
    for batch in tqdm(loader, desc="Validation", leave=False):
        batch = {name: value.to(device) for name, value in batch.items()}
        for i, method in enumerate(CONTROLS):
            total, count = _errors(_predict_pair(model, batch, method), batch, training=False)
            totals[i] += total
            counts[i] += count
    if not torch.isfinite(totals).all() or (counts == 0).any():
        raise ValueError("Validation requires finite scores and support for every metric.")
    return {
        name: dict(zip(METRICS, row, strict=True))
        for name, row in zip(CONTROLS, (totals / counts).tolist(), strict=True)
    }


def train_rgbd(config: RGBDTrainingConfig, *, resume: bool, smoke: bool) -> dict:
    directory = config.output_dir / "smoke" if smoke else config.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / ".training.lock", timeout=0):
        return _run(config, directory, resume, smoke)


def _run(config: RGBDTrainingConfig, directory: Path, resume: bool, smoke: bool) -> dict:
    manifest, digest = load_training_manifest_snapshot(config.manifest)
    datasets = {}
    camera_digests = {}
    for split in ("train", "validation"):
        training = split == "train"
        cameras = {
            e.sequence_id: e.training_camera or load_prepared_camera(e, config.prepared_root)
            for e in manifest.entries(split)
        }
        # Validation cameras are external to the manifest. Bind their exact poses to resume.
        camera_digests[split] = hashlib.sha256(
            json.dumps({k: asdict(v) for k, v in cameras.items()}, sort_keys=True).encode()
        ).hexdigest()
        datasets[split] = TemporalWindowDataset(
            manifest,
            split,
            TemporalWindowDatasetConfig(
                paired_targets=True,
                crop_height=config.crop_height if training else None,
                crop_width=config.crop_width if training else None,
                crop_mode="random" if training else "center",
                seed=config.seed,
            ),
            label_cameras=cameras,
        )
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()}
    if not config.symmetric_depth_weights:
        # Preserve the identity of existing directional runs on resume.
        settings.pop("symmetric_depth_weights")
    identity = {
        "schema": SYMMETRIC_CHECKPOINT_SCHEMA
        if config.symmetric_depth_weights
        else RGBD_CHECKPOINT_SCHEMA,
        "manifest_sha256": digest,
        "cameras_sha256": camera_digests,
        "config": settings,
        "smoke": smoke,
    }
    snapshot = directory / "training.pt"
    if snapshot.exists() != resume:
        raise ValueError(f"Existing checkpoint and --resume flag must agree for {snapshot}.")
    torch.manual_seed(config.seed)
    model = RGBDWindowSmoother(symmetric_depth_weights=config.symmetric_depth_weights).to(
        config.device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    # Epoch zero is the reproducible RGB-weighted control and the fallback for selection.
    selected = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch, best_time = 0, float("inf")
    history = []
    if resume:
        state = torch.load(snapshot, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError(
                "Training configuration, camera labels or manifest changed since checkpoint."
            )
        model.load_state_dict(state["latest"])
        optimizer.load_state_dict(state["optimizer"])
        history, selected = state["history"], state["selected"]
        best_epoch, best_time = state["best_epoch"], state["best_time"]
    train, validation = datasets["train"], datasets["validation"]
    target_epochs = 1 if smoke else config.epochs
    for epoch in range(len(history) + 1, target_epochs + 1):
        train.set_epoch(epoch)
        generator = torch.Generator().manual_seed(config.seed + epoch)
        order = torch.randperm(len(train), generator=generator).tolist()
        loader = DataLoader(Subset(train, order[:2] if smoke else order), batch_size=1)
        validation_set = Subset(validation, [0, len(validation) - 1]) if smoke else validation
        model.train()
        loss_sum = 0.0
        for batch in tqdm(loader, desc=f"Training epoch {epoch}", leave=False):
            batch = {name: value.to(config.device) for name, value in batch.items()}
            pred = _predict_pair(model, batch, "learned")
            total, count = _errors(pred, batch, training=True)
            metric, edge, temporal = total / count.clamp_min(1)
            loss = metric + edge + 4 * temporal
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item()
        scores = _validate(model, DataLoader(validation_set, batch_size=1), config.device)
        learned, control = scores["learned"], scores["rgb_average"]
        if (
            # A sub-micro-unit change in log depth is within float32 reduction noise.
            learned["temporal"] < min(best_time, control["temporal"]) - 1e-6
            and learned["edge_inverse_depth"] <= control["edge_inverse_depth"]
            and learned["log_depth"] <= scores["raw"]["log_depth"] + 0.01
        ):
            best_epoch, best_time = epoch, learned["temporal"]
            selected = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(
            {
                "epoch": epoch,
                "steps": len(loader),
                "mean_loss": loss_sum / len(loader),
                "validation_pairs": len(validation_set),
                "validation": scores,
            }
        )
        _atomic_torch_save(
            snapshot,
            {
                "identity": identity,
                "history": history,
                "latest": model.state_dict(),
                "selected": selected,
                "best_epoch": best_epoch,
                "best_time": best_time,
                "optimizer": optimizer.state_dict(),
            },
        )
    report = {"identity": identity, "selected_epoch": best_epoch, "epochs": history}
    _atomic_json_save(directory / "training_report.json", report)
    return report
