"""Estimate a smooth background and find foreground supported by its residual."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


NEIGHBORHOOD = np.ones((3, 3), dtype=np.uint8)


@dataclass(frozen=True)
class BackgroundModel:
    image: np.ndarray
    score: np.ndarray
    cutoff: int
    light_span: float
    border_noise: float


def polynomial_terms(x, y):
    """Coordinates and their products for a planar or quadratic RGB surface."""
    return np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=-1)


def robust_fit(terms, colors):
    coefficients = np.linalg.lstsq(terms, colors, rcond=None)[0]
    errors = np.linalg.norm(terms @ coefficients - colors, axis=1)
    typical = np.median(errors)
    mad = np.median(np.abs(errors - typical))
    inliers = errors <= max(2.0, typical + 3 * 1.4826 * mad)
    if inliers.sum() >= 4 * terms.shape[1]:
        coefficients = np.linalg.lstsq(terms[inliers], colors[inliers], rcond=None)[0]
    return coefficients.astype(np.float32)


def background_floor(errors):
    center = np.median(errors)
    mad = np.median(np.abs(errors - center))
    return float(max(4, center + 4 * 1.4826 * mad + 2, np.percentile(errors, 90) + 2))


def residual_cutoff(score, floor, sensitivity):
    """Look for the first distinct foreground peak in a log histogram."""
    histogram = np.bincount(score.ravel(), minlength=256)
    curve = gaussian_filter1d(np.log10(histogram + 1), 3, mode="nearest")
    background_peak = int(np.argmax(curve))
    bottom = background_peak
    for peak in range(background_peak + 1, 256):
        if curve[peak] < curve[bottom]:
            bottom = peak
        right = curve[peak + 1] if peak < 255 else -np.inf
        if curve[peak] < curve[peak - 1] or curve[peak] <= right or curve[peak] - curve[bottom] < 0.2:
            continue
        level = curve[bottom] + 0.4 * (curve[peak] - curve[bottom])
        candidates = np.flatnonzero(curve[background_peak:bottom + 1] <= level)
        if candidates.size:
            cutoff = background_peak + candidates[0]
            return int(np.clip(round(max(floor, cutoff - sensitivity)), 4, 255))
    otsu = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    cutoff = np.sqrt(floor * max(floor, otsu))
    return int(np.clip(round(max(floor, cutoff - sensitivity)), 4, 255))


def estimate_background(rgb, sensitivity, *, reject_noisy_border):
    """Fit the border first, then refine against likely interior background pixels."""
    height, width = rgb.shape[:2]
    if min(height, width) < 12:
        return None
    rows = np.linspace(0, height - 1, min(144, height), dtype=int)
    cols = np.linspace(0, width - 1, min(144, width), dtype=int)
    y, x = np.meshgrid(2 * rows / (height - 1) - 1, 2 * cols / (width - 1) - 1, indexing="ij")
    terms = polynomial_terms(x, y)
    samples = rgb[rows[:, None], cols].astype(np.float32)
    band = max(2, round(0.04 * min(height, width)))
    border = (
        (rows[:, None] < band) | (rows[:, None] >= height - band)
        | (cols < band) | (cols >= width - band)
    )

    coefficients = np.zeros((6, 3), dtype=np.float32)
    coefficients[:3] = robust_fit(terms[border, :3], samples[border])
    prediction = np.clip(terms @ coefficients, 0, 255)
    residual = np.linalg.norm(samples - prediction, axis=2)
    floor = background_floor(residual[border])
    likely_foreground = (residual > max(5, 1.4 * floor)).astype(np.uint8)
    background = cv2.dilate(likely_foreground, NEIGHBORHOOD) == 0
    if background.mean() >= 0.55 and background.sum() >= 24:
        refined = robust_fit(terms[background], samples[background])
        curved = np.clip(terms @ refined, 0, 255)
        new_residual = np.linalg.norm(samples - curved, axis=2)
        old_error = np.percentile(residual[background], 80)
        new_error = np.percentile(new_residual[background], 80)
        # Adopt curvature when it improves the quiet region and still fits the frame.
        if new_error + 0.25 < old_error and background_floor(new_residual[border]) <= floor + 2:
            coefficients, prediction = refined, curved
            floor = background_floor(new_residual[border])
    if reject_noisy_border and floor > 18:
        return None

    y = np.linspace(-1, 1, height, dtype=np.float32)[:, None, None]
    x = np.linspace(-1, 1, width, dtype=np.float32)[None, :, None]
    constant, bx, by, bxx, bxy, byy = coefficients
    fitted = (constant + x * (bx + x * bxx)) + y * (by + y * byy + x * bxy)
    np.clip(fitted, 0, 255, out=fitted)
    image = np.rint(fitted).astype(np.uint8)
    fitted -= rgb
    distance = np.sqrt(np.einsum("ijk,ijk->ij", fitted, fitted))
    score = np.rint(np.clip(distance, 0, 255)).astype(np.uint8)
    lighting = prediction @ np.array([0.299, 0.587, 0.114])
    return BackgroundModel(image, score, residual_cutoff(score, floor, sensitivity),
                           float(np.ptp(lighting)), floor)


def estimate_local_background(gray, sensitivity):
    """Use opening and closing to remove isolated bright and dark details."""
    short_side = min(gray.shape)
    size = 2 * max(6, round(0.065 * short_side)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    score = np.maximum(bright, dark)
    image = np.where(bright >= dark, gray - bright, gray + dark)
    band = max(2, round(0.04 * short_side))
    border = np.concatenate((score[:band].ravel(), score[-band:].ravel(),
                             score[:, :band].ravel(), score[:, -band:].ravel()))
    floor = background_floor(border)
    lower, upper = np.percentile(image[::4, ::4], (10, 90))
    return BackgroundModel(image, score, residual_cutoff(score, floor, sensitivity),
                           float(upper - lower), floor)


def is_broad_illumination(gray, mask):
    """Check whether a large foreground region may be uneven illumination."""
    if mask.mean() < 0.22 * 255:
        return False
    frame = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    if np.count_nonzero(frame) > 0.30 * frame.size:
        return True
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, NEIGHBORHOOD) > 0
    contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, NEIGHBORHOOD)[edge]
    return bool(contrast.size and np.median(contrast) <= 7)


def improve_foreground(
    model, baseline, accepted, min_area, connectivity, *, sensitivity=0, allow_empty=False, local=False,
):
    """Correct a smooth lighting gradient, or add isolated low-contrast regions."""
    smooth_gradient = model.light_span >= max(20, 2.5 * model.border_noise)
    cutoff = model.cutoff
    if not (local or smooth_gradient) and model.border_noise <= 10:
        weak_cutoff = model.border_noise + max(0, 3 - sensitivity)
        cutoff = min(cutoff, round(weak_cutoff))
    raw = (model.score > cutoff).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=connectivity)
    x, y, width, height, area = stats.T
    substantial = (area >= min_area) & (area <= 0.24 * raw.size)
    substantial[0] = False
    frame_touch = (x == 0) | (y == 0) | (x + width == raw.shape[1]) | (y + height == raw.shape[0])
    compact = (area >= 0.26 * width.astype(float) * height) & (np.minimum(width, height) >= 3)
    plausible = substantial & compact & ~frame_touch
    existing = baseline > 0
    if not plausible.any():
        if allow_empty and existing.any() and raw.mean() < 0.005 and not substantial.any() and (
            model.border_noise <= 8 or (local and raw.mean() < 0.0005)
        ):
            return np.zeros_like(baseline), None, cutoff
        return None
    proposed = plausible[labels]
    if proposed.mean() > 0.42:
        return None

    outside = np.count_nonzero(existing & ~proposed)
    existing_area = np.count_nonzero(existing)
    if (smooth_gradient or local) and model.border_noise <= 18 and outside > 0.25 * existing_area:
        # Retain foreground that already agrees with the fitted background residual.
        supported = existing & (raw > 0)
        if np.count_nonzero(supported & ~proposed) <= 0.08 * max(1, supported.sum()):
            return proposed.astype(np.uint8) * 255, None, cutoff
    if local:
        return None

    # Removed components are background evidence, so they cannot veto valid additions.
    accepted_mask = (accepted > 0).astype(np.uint8)
    old_areas = np.bincount(accepted.ravel())[1:]
    references = old_areas[(old_areas >= min_area) & (old_areas <= 0.2 * raw.size)]
    if references.size:
        typical = np.median(references)
        plausible &= area <= 2.8 * typical
        if model.border_noise > 18:
            if references.size < 3 or not allow_empty:
                return None
            plausible &= (area >= 0.50 * typical) & (area <= 1.8 * typical)
    elif existing_area > 0.25 * raw.size:
        return None

    near = cv2.dilate(accepted_mask, NEIGHBORHOOD, iterations=2) > 0
    contact = np.bincount(labels[near], minlength=len(stats))
    plausible &= contact <= 0.02 * area
    for index in np.flatnonzero(plausible):
        left, top, w, h = stats[index, :4]
        pad = max(3, min(12, round(0.15 * min(w, h))))
        bounds = np.s_[max(0, top - pad):top + h + pad, max(0, left - pad):left + w + pad]
        region = labels[bounds] == index
        ring = (cv2.dilate(region.astype(np.uint8), NEIGHBORHOOD, iterations=pad) > 0) & ~region
        ring_scores = model.score[bounds][ring]
        if ring_scores.size == 0 or np.percentile(ring_scores, 70) >= cutoff:
            plausible[index] = False
    if not plausible.any():
        return None
    added = plausible[labels].astype(np.uint8) * 255
    return cv2.bitwise_or(accepted_mask * 255, added), added, cutoff
