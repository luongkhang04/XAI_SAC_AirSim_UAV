from __future__ import annotations

from pathlib import Path

import numpy as np


def save_visual_explanation(
    depth_m: np.ndarray,
    attributions: list[float] | np.ndarray,
    output_path: str | Path,
    grid_shape: tuple[int, int] = (5, 5),
    max_depth_m: float = 15.0,
    max_regions: int = 3,
) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("opencv-python is required to save visual explanations.") from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    depth = np.nan_to_num(depth_m, nan=max_depth_m, posinf=max_depth_m)
    depth = np.clip(depth, 0.0, max_depth_m)
    # Use proximity-style grayscale: nearer obstacles are brighter.
    base_gray = ((1.0 - depth / max_depth_m) * 255.0).astype(np.uint8)
    canvas = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)

    # Only image-feature attributions map to depth cells; state attributions are
    # included in JSON/text but not painted onto the depth image.
    attrs = np.asarray(attributions, dtype=np.float32)[: grid_shape[0] * grid_shape[1]]
    scores = np.abs(attrs)
    if np.max(scores) <= 1e-9:
        cv2.imwrite(str(output_path), canvas)
        return

    ranked_cells = np.argsort(-scores)[:max_regions]
    colors = [(0, 0, 255), (0, 180, 255), (0, 255, 255)]
    for rank, flat_idx in enumerate(ranked_cells):
        if scores[flat_idx] <= 1e-9:
            continue
        # Expand the influential cell to the connected obstacle surface at a
        # similar depth, approximating the visual explanation from the paper.
        mask = obstacle_region_mask(depth, flat_idx, grid_shape, max_depth_m=max_depth_m)
        if not mask.any():
            continue
        color_layer = np.zeros_like(canvas)
        color_layer[mask] = colors[min(rank, len(colors) - 1)]
        canvas = cv2.addWeighted(canvas, 1.0, color_layer, 0.45, 0.0)

    draw_grid(canvas, grid_shape)
    cv2.imwrite(str(output_path), canvas)


def obstacle_region_mask(
    depth_m: np.ndarray,
    flat_cell_idx: int,
    grid_shape: tuple[int, int],
    max_depth_m: float,
    tolerance_m: float = 0.75,
) -> np.ndarray:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("opencv-python is required to segment obstacle regions.") from exc

    rows, cols = grid_shape
    row = flat_cell_idx // cols
    col = flat_cell_idx % cols
    height, width = depth_m.shape[:2]
    y0 = int(row * height / rows)
    y1 = int((row + 1) * height / rows)
    x0 = int(col * width / cols)
    x1 = int((col + 1) * width / cols)

    cell = depth_m[y0:y1, x0:x1]
    if cell.size == 0 or not np.isfinite(cell).any():
        return np.zeros_like(depth_m, dtype=bool)

    local_idx = np.nanargmin(cell)
    local_y, local_x = np.unravel_index(local_idx, cell.shape)
    seed_y = y0 + int(local_y)
    seed_x = x0 + int(local_x)
    seed_depth = float(depth_m[seed_y, seed_x])
    if seed_depth >= max_depth_m:
        return np.zeros_like(depth_m, dtype=bool)

    # Grow from the closest pixel in the selected cell to neighboring pixels
    # with similar depth, then keep only the connected component containing it.
    candidates = np.isfinite(depth_m) & (np.abs(depth_m - seed_depth) <= tolerance_m)
    candidates &= depth_m < max_depth_m
    count, labels = cv2.connectedComponents(candidates.astype(np.uint8))
    if count <= 1:
        return candidates

    component_id = labels[seed_y, seed_x]
    if component_id == 0:
        return np.zeros_like(depth_m, dtype=bool)
    return labels == component_id


def draw_grid(canvas: np.ndarray, grid_shape: tuple[int, int]) -> None:
    import cv2

    rows, cols = grid_shape
    height, width = canvas.shape[:2]
    for row in range(1, rows):
        y = int(row * height / rows)
        cv2.line(canvas, (0, y), (width - 1, y), (180, 180, 180), 1)
    for col in range(1, cols):
        x = int(col * width / cols)
        cv2.line(canvas, (x, 0), (x, height - 1), (180, 180, 180), 1)
