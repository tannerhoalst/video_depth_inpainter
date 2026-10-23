"""Image-only text masks, explicit foreground depth, and target-space preservation."""

from __future__ import annotations

import gc
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor

from .depth import validate_model_assets


def load_text_mask(path: Path, image: Image.Image, original_size: list[int]) -> np.ndarray:
    """Masks are white text on black, in oriented original or processed coordinates."""
    with Image.open(path) as source:
        mask = ImageOps.exif_transpose(source).convert("L")
        if mask.size not in (image.size, tuple(original_size)):
            raise ValueError("Text mask must match the oriented original or processed image size.")
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    return np.asarray(mask) >= 128


def refine_text_regions(image: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Separate lettering from its local background using a GrabCut colour model.

    This is a heuristic, not a glyph ground-truth mask. Never silently fall back to
    copying a rectangular image patch when refinement finds no foreground.
    """
    height, width = image.shape[:2]
    result = np.zeros((height, width), dtype=bool)
    regions = []
    for box in boxes:
        box = np.asarray(box)
        if box.shape == (4,):
            x0, y0, x1, y1 = box
            polygon = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        elif box.shape == (4, 2):
            polygon = box
        else:
            raise ValueError("Text regions must be xyxy boxes or four-point polygons.")
        polygon = np.rint(polygon).astype(np.int32)
        x0, y0 = polygon.min(axis=0)
        x1, y1 = polygon.max(axis=0)
        x0, x1 = np.clip([x0, x1], 0, width)
        y0, y1 = np.clip([y0, y1], 0, height)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        margin = max(4, round(min(x1 - x0, y1 - y0) * 0.15))
        left, top = max(0, x0 - margin), max(0, y0 - margin)
        right, bottom = min(width, x1 + margin), min(height, y1 + margin)
        crop = np.ascontiguousarray(image[top:bottom, left:right])
        labels = np.full(crop.shape[:2], cv2.GC_BGD, dtype=np.uint8)
        local_polygon = polygon - np.array([left, top], dtype=np.int32)
        cv2.fillPoly(labels, [local_polygon], cv2.GC_PR_FGD)
        if not (labels == cv2.GC_BGD).any():
            regions.append({"polygon": polygon.tolist(), "status": "no-background-seed"})
            continue
        # OpenCV's local colour clustering is seeded for reproducible CLI runs.
        cv2.setRNGSeed(666)
        cv2.grabCut(
            crop,
            labels,
            None,
            np.zeros((1, 65)),
            np.zeros((1, 65)),
            5,
            cv2.GC_INIT_WITH_MASK,
        )
        glyph = ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).astype(np.uint8)
        # Tiny remnants usually indicate failed refinement, not a useful text mask.
        if glyph.sum() < max(9, cv2.contourArea(polygon) * 0.02):
            glyph.fill(0)
        # Include antialiasing/outline fringes without moving the whole detection box.
        glyph = cv2.dilate(glyph, np.ones((3, 3), np.uint8)).astype(bool)
        result[top:bottom, left:right] |= glyph
        regions.append(
            {
                "box": [int(x0), int(y0), int(x1), int(y1)],
                "polygon": polygon.tolist(),
                "status": "refined" if glyph.any() else "empty-refinement",
                "pixels": int(glyph.sum()),
            }
        )
    return result, regions


@torch.inference_mode()
def detect_text(
    image: Image.Image,
    checkpoint: Path,
    device: torch.device,
    threshold: float = 0.6,
    min_height_fraction: float = 0.0,
) -> tuple[np.ndarray, dict]:
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    validate_model_assets(checkpoint, "ocr")
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("--text-threshold must lie in (0,1).")
    if not math.isfinite(min_height_fraction) or not 0 <= min_height_fraction <= 1:
        raise ValueError("Minimum text height fraction must lie in [0,1].")
    processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForObjectDetection.from_pretrained(checkpoint, local_files_only=True)
    model = model.eval().to(device)
    inputs = processor(images=image, return_tensors="pt").to(device)
    prediction = model(**inputs)
    detections = processor.post_process_object_detection(
        prediction,
        target_sizes=torch.tensor([[image.height, image.width]], device=device),
        box_threshold=threshold,
    )[0]
    boxes = detections["boxes"].float().cpu().numpy()
    scores = detections["scores"].float().cpu().tolist()
    del model, prediction, inputs, detections
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    selected, selection = select_caption_regions(boxes, image.height, min_height_fraction)
    mask, regions = refine_text_regions(np.array(image), selected)
    return mask, {
        "detector": "PP-OCRV5_server_det",
        "threshold": threshold,
        "detected_boxes": boxes.tolist(),
        "scores": scores,
        "selection": selection,
        "regions": regions,
        "unresolved_regions": sum(region["status"] != "refined" for region in regions),
        "refinement": "grabcut-with-one-pixel-outline-margin",
        "warning": "Automatic masks are approximate; inspect text_mask.png or supply --text-mask.",
    }


def select_caption_regions(
    boxes: np.ndarray, image_height: int, min_height_fraction: float
) -> tuple[np.ndarray, list[dict]]:
    """Select prominent captions by rotated short-side height, not word length.

    This is an explicit size heuristic, not semantic foreground classification.
    Small background lettering keeps its scene depth. Manual masks bypass it.
    """
    selected, metadata = [], []
    for index, box in enumerate(boxes):
        if box.shape == (4,):
            height = min(float(box[2] - box[0]), float(box[3] - box[1]))
        else:
            height = min(cv2.minAreaRect(np.asarray(box, dtype=np.float32))[1])
        keep = height >= image_height * min_height_fraction
        if keep:
            selected.append(index)
        metadata.append(
            {
                "detection_index": index,
                "height_px": height,
                "selected": keep,
                "reason": "prominent-caption" if keep else "small-background-text",
            }
        )
    return boxes[selected], metadata


def apply_text_depth(depth: Tensor, mask: Tensor, foreground_m: float) -> Tensor:
    if mask.shape != depth.shape or mask.dtype != torch.bool:
        raise ValueError("Text mask must be boolean with the same shape as depth.")
    if not math.isfinite(foreground_m) or not 0.05 < foreground_m <= 500:
        raise ValueError("Text depth must lie in (0.05,500] metres (virtual for DA3).")
    return torch.where(mask, depth.new_tensor(foreground_m), depth)


def project_text_mask(
    mask: Tensor, depth: Tensor, intrinsics: Tensor, transform: Tensor, renderer
) -> Tensor:
    """Use the same splat visibility and weights as RGB, never unwarped text coordinates."""
    render = renderer(mask[:, None].float(), depth, intrinsics, intrinsics, transform)
    # A fully text-covered pixel avoids restoring background from mixed splats.
    return (
        (render.right_warped[:, 0] >= 0.999)
        & render.target_depth_valid
        & ~render.disocclusion
        & ~render.collision
    )
