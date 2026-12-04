from __future__ import annotations

import numpy as np


def estimate_object_depth(
    depth_map: np.ndarray | None,
    bbox: list[float] | tuple[float, float, float, float],
    inner_fraction: float = 0.5,
) -> float | None:
    """
    Return the median depth in the central part of a detection box.

    The model's output is retained as a depth estimate only. Callers must
    not treat it as a validated physical distance without calibration.
    """
    if depth_map is None:
        return None

    depth = np.asarray(depth_map)
    if depth.ndim != 2 or depth.size == 0:
        return None

    if len(bbox) != 4:
        return None

    height, width = depth.shape
    x1, y1, x2, y2 = map(float, bbox)

    x1 = max(0, min(int(round(x1)), width))
    x2 = max(0, min(int(round(x2)), width))
    y1 = max(0, min(int(round(y1)), height))
    y2 = max(0, min(int(round(y2)), height))

    if x2 <= x1 or y2 <= y1:
        return None

    fraction = min(max(float(inner_fraction), 0.1), 1.0)
    margin_x = int((x2 - x1) * (1.0 - fraction) / 2.0)
    margin_y = int((y2 - y1) * (1.0 - fraction) / 2.0)

    roi = depth[
        y1 + margin_y:y2 - margin_y,
        x1 + margin_x:x2 - margin_x,
    ]

    if roi.size == 0:
        return None

    valid = roi[np.isfinite(roi) & (roi > 0)]
    if valid.size == 0:
        return None

    return float(np.median(valid))
