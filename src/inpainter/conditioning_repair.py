"""Conservative same-frame interpolation for isolated gaps in rendered RGB."""

from __future__ import annotations

import cv2
import numpy as np


def repair_isolated_holes(rgb: np.ndarray, edit_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return repaired RGB and the exact repaired subset of the original edit mask.

    Large disocclusions, image borders, and gaps near them remain model inputs.
    All thresholds are native-image pixels. No neighboring video frame is used.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB must be an HxWx3 uint8 array.")
    if edit_mask.shape != rgb.shape[:2] or edit_mask.dtype != np.bool_:
        raise ValueError("The edit mask must be an HxW boolean array matching RGB.")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(edit_mask.astype(np.uint8))
    selected = np.zeros(count, bool)
    height, width = edit_mask.shape
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        selected[index] = (
            area <= 256
            and max(w, h) <= 24
            and min(x, y) >= 5
            and x + w + 5 < width
            and y + h + 5 < height
        )
    eligible = selected[labels]
    protected = edit_mask & ~eligible
    near_protected = cv2.dilate(protected.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    selected[np.unique(labels[eligible & near_protected])] = False
    # A compact but broad component can still require too much interpolation.
    distance = cv2.distanceTransform(edit_mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    selected[np.unique(labels[distance > 4])] = False
    repaired_mask = selected[labels]
    if not repaired_mask.any():
        return rgb.copy(), repaired_mask
    filled = cv2.inpaint(rgb, repaired_mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    # Explicitly preserve every pixel outside the selected holes.
    result = rgb.copy()
    result[repaired_mask] = filled[repaired_mask]
    return result, repaired_mask
