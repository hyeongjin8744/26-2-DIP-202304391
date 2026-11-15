"""Channel selection, filtering and thresholding for HW06."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, uniform_filter1d

from background_model import (
    estimate_background, estimate_local_background, improve_foreground, is_broad_illumination,
)


AUTO = "자동"
BRIGHT = "밝은 물체 (Otsu)"
DARK = "어두운 물체 (Otsu)"
COLOR = "배경과 색이 다른 물체"
OTSU_COLOR = "Otsu + 배경색 차이"
LOCAL = "조명이 고르지 않은 사진 (지역 임계값)"
BACKGROUND = "배경 밝기·색 보정"
BACKGROUND_RECOVERY = "기본 분할 + 희미한 물체 보완"
LOCAL_BACKGROUND = "주변 밝기 보정"
MANUAL = "고정 임계값"
TOPHAT = "White top-hat (밝은 물체)"
LEAVES = "낙엽 (밝기·색 차이)"
ROAD_LEAVES = "도로 표시 위 낙엽 (밝기·색·질감)"
SMALL_LEAVES = "작은 낙엽 (색·국소 밝기)"
DARK_SURFACE_MARKS = "어두운 바탕 위 밝은 무늬"
LOW_CONTRAST = "작은 물체 (낮은 대비·경계)"
LEAF_COMBINED = "배경색 + White top-hat"
HW5 = "HW#5 기준 (밝기 110)"
MODES = (AUTO, BACKGROUND, LEAVES, ROAD_LEAVES, DARK_SURFACE_MARKS, LOW_CONTRAST,
         BRIGHT, DARK, MANUAL, LOCAL, TOPHAT, COLOR, HW5)

AUTO_CHANNEL = "자동 선택"
GRAY = "회색조"
CHANNELS = (AUTO_CHANNEL, GRAY, "RGB R", "RGB G", "RGB B",
            "HSV S", "HSV V", "Lab L", "Lab a", "Lab b")
FIXED_CHANNEL_MODES = (BACKGROUND, COLOR, LEAVES, ROAD_LEAVES, DARK_SURFACE_MARKS, LOW_CONTRAST, HW5)

MEDIAN = "중간값 블러"
GAUSSIAN = "가우시안 블러"
NO_BLUR = "필터 없음"
BLUR_MODES = (MEDIAN, GAUSSIAN, NO_BLUR)

LIGHT_FOREGROUND = "밝은 물체"
DARK_FOREGROUND = "어두운 물체"
POLARITIES = (AUTO, LIGHT_FOREGROUND, DARK_FOREGROUND)

SQUARE = np.ones((3, 3), dtype=np.uint8)


@dataclass(frozen=True)
class ThresholdResult:
    mask: np.ndarray
    method: str
    cutoff: int | None = None
    score: np.ndarray | None = None
    score_label: str = ""
    background: np.ndarray | None = None
    recovered: np.ndarray | None = None


def select_channel(rgb, gray, name):
    """Extract the actual 8-bit plane used by the threshold stage."""
    if name in (GRAY, AUTO_CHANNEL):
        return gray
    if name.startswith("RGB "):
        return rgb[:, :, "RGB".index(name[-1])]
    if name.startswith("HSV "):
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, "HSV".index(name[-1])]
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, "Lab".index(name[-1])]


def smooth(image, blur, size=5):
    if blur == NO_BLUR or size == 1:
        return image
    if blur in (GAUSSIAN, "가우시안 블러 (5×5)"):
        return cv2.GaussianBlur(image, (size, size), 0)
    return cv2.medianBlur(image, size)


def otsu_threshold(plane):
    threshold, _ = cv2.threshold(plane, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return int(threshold)


def binary_threshold(plane, cutoff, *, dark=False):
    flag = cv2.THRESH_BINARY_INV if dark else cv2.THRESH_BINARY
    return cv2.threshold(plane, cutoff, 255, flag)[1]


def background_threshold(rgb, sensitivity, *, baseline=None, accepted=None, min_area=35, connectivity=4):
    """Use a modeled background directly, or check it against the automatic mask."""
    grayscale_baseline = baseline is not None and baseline.method in (BRIGHT, DARK)
    model = estimate_background(
        rgb, sensitivity, reject_noisy_border=baseline is not None and not grayscale_baseline,
    )
    rgb_distance = "추정 배경과의 RGB 거리"
    if baseline is None:
        if model is None:
            return None
        return ThresholdResult(binary_threshold(model.score, model.cutoff), BACKGROUND, model.cutoff,
                               model.score, rgb_distance, model.image)
    if model is not None:
        improved = improve_foreground(
            model, baseline.mask, accepted, min_area, connectivity,
            sensitivity=sensitivity, allow_empty=grayscale_baseline,
        )
        if improved is not None:
            mask, recovered, cutoff = improved
            method = BACKGROUND_RECOVERY if recovered is not None else BACKGROUND
            return ThresholdResult(mask, method, cutoff, model.score, rgb_distance, model.image, recovered)

    if not grayscale_baseline or min(rgb.shape[:2]) < 12:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if not is_broad_illumination(gray, baseline.mask):
        return None
    model = estimate_local_background(gray, sensitivity)
    improved = improve_foreground(
        model, baseline.mask, accepted, min_area, connectivity, allow_empty=True, local=True,
    )
    if improved is None:
        return None
    mask, _, cutoff = improved
    return ThresholdResult(mask, LOCAL_BACKGROUND, cutoff, model.score,
                           "추정 배경과의 국소 밝기 차이", model.image)


def color_difference(lab, border):
    """Measure distance from the typical a/b color along the image border."""
    chroma = lab[:, :, 1:].astype(np.float32)
    background = np.median(chroma[border], axis=0)
    return np.clip(np.linalg.norm(chroma - background, axis=2), 0, 255).astype(np.uint8)


def top_hat(plane, size):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(plane, cv2.MORPH_TOPHAT, kernel)


def default_leaf_window(shape):
    return 2 * max(4, round(0.0105 * min(shape))) + 1


def leaf_candidates(gray, size, sensitivity):
    """Keep small, spatially coherent responses after local background removal."""
    response = top_hat(gray, size)
    cutoff = int(np.clip(otsu_threshold(response) - sensitivity, 8, 255))
    candidate = binary_threshold(response, cutoff)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    widths, heights, areas = stats[:, 2:5].T
    keep = (
        (areas >= 16) & (areas <= 0.006 * gray.size)
        & (areas >= 0.27 * widths * heights)
        & (np.maximum(widths, heights) <= 7 * np.minimum(widths, heights))
    )
    keep[0] = False
    return keep[labels].astype(np.uint8) * 255, candidate, response, cutoff


def credible_leaf_additions(color, candidate, min_area):
    """Reject a top-hat response dominated by many small background fragments."""
    counts = []
    for mask in (color, candidate):
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, SQUARE)
        _, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        counts.append(int(np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= min_area)))
    return max(1, 0.35 * counts[0]) <= counts[1] <= max(12, 2.6 * counts[0])


def clean_leaf_proposal(mask):
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, SQUARE)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, ellipse)


def pale_leaf_regions(
    filtered, lab, used, background, *, sensitivity, min_area, max_area, connectivity, window,
):
    """Recheck compact highlights that just missed the main leaf threshold."""
    proposal, _, response, cutoff = leaf_candidates(filtered, window, sensitivity + 4)
    proposal = clean_leaf_proposal(proposal)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(proposal, connectivity=connectivity)
    overlap = np.bincount(labels[used], minlength=count)
    keep = np.zeros(count, dtype=bool)
    for index, (x, y, width, height, area) in enumerate(stats[1:], start=1):
        if not min_area <= area <= max_area or overlap[index] > 0.12 * area:
            continue
        box = np.s_[y:y + height, x:x + width]
        region = labels[box] == index
        color = np.median(lab[box][region], axis=0)
        keep[index] = (
            color[0] >= background[0] + 40 and color[2] >= background[2] + 2
            and np.median(response[box][region]) >= 1.4 * cutoff
        )
    return keep[labels] & ~used


def fine_leaf_regions(
    rgb, gray, foreground, method, sensitivity, min_area, connectivity, *, filtered=None, local_size=None,
):
    """Find thin or weak warm-colored pieces independently of the wide opening."""
    if min(gray.shape) < 24 or not 0.002 < np.mean(foreground) < 0.35:
        return None
    fine = cv2.medianBlur(rgb, 3)
    lab = cv2.cvtColor(fine, cv2.COLOR_RGB2LAB)
    background = np.median(lab[~foreground], axis=0)
    foreground_color = np.median(lab[foreground], axis=0)
    if foreground_color[0] - background[0] < 22 or foreground_color[2] - background[2] < 16:
        return None

    thin = method == LEAF_COMBINED
    if thin:
        # Use a light blur and an area criterion to retain narrow highlights.
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        response = top_hat(cv2.GaussianBlur(gray, (0, 0), 1.1), 7)
        cutoff = max(16, 20 - sensitivity // 2)
        proposal = ((response >= cutoff) & (lab[:, :, 2] >= background[2] + 2)).astype(np.uint8)
    else:
        proposal = foreground_mask(gray, fine, COLOR, sensitivity).mask
        proposal = clean_leaf_proposal(proposal)

    _, labels, stats, _ = cv2.connectedComponentsWithStats(proposal, connectivity=connectivity)
    overlap = np.bincount(labels[foreground], minlength=len(stats))
    accepted = np.zeros(len(stats), dtype=bool)
    max_area = max(6 * min_area, round(0.00025 * gray.size))
    for index, (x, y, width, height, area) in enumerate(stats[1:], start=1):
        if not min_area <= area <= max_area or overlap[index] > 0.12 * area:
            continue
        if thin and (max(width, height) < 10 or not 1.9 * min(width, height) < max(width, height)):
            continue
        box = np.s_[y:y + height, x:x + width]
        region = labels[box] == index
        warm = np.median(lab[box][region], axis=0)
        if thin:
            accepted[index] = (
                warm[2] >= background[2] + 4
                and np.median(response[box][region]) >= 1.5 * cutoff
            )
        else:
            accepted[index] = warm[1] >= background[1] - 8 and warm[2] >= background[2] + 12
    details = accepted[labels] & ~foreground
    if thin and filtered is not None:
        details |= pale_leaf_regions(
            filtered, lab, foreground | details, background,
            sensitivity=sensitivity, min_area=min_area, max_area=max_area, connectivity=connectivity,
            window=local_size or default_leaf_window(gray.shape),
        )
    return details if details.any() else None


def painted_band(paint):
    """Find a broad stripe supported by warm, textured pixels across the frame."""
    height, width = paint.shape
    if min(height, width) < 128:
        return None
    profile = uniform_filter1d(paint.mean(axis=1), max(5, round(0.038 * height)))
    peak = int(profile.argmax())
    if profile[peak] < max(0.30, 1.8 * np.median(profile)):
        return None

    rows = np.arange(height)
    edges = np.linspace(0, width, 9, dtype=int)
    centers = []
    for left, right in zip(edges[:-1], edges[1:]):
        fraction = paint[:, left:right].mean(axis=1)
        weights = np.maximum(fraction - 0.20, 0) ** 2
        weights[np.abs(rows - peak) > 0.135 * height] = 0
        total = weights.sum()
        if total > 0.001 * height:
            centers.append(((left + right) / 2, (weights @ rows) / total, total))
    if len(centers) < 6:
        return None

    x, y, weights = np.asarray(centers).T
    slope, intercept = np.polyfit(x, y, 1, w=np.sqrt(weights))
    row, col = np.ogrid[:height, :width]
    if paint[np.abs(row - (intercept + slope * col)) <= 0.06 * height].mean() < 0.28:
        return None

    shift = slope * (col - (width - 1) / 2)
    aligned_rows = np.clip(np.rint(row + shift), 0, height - 1).astype(np.int32)
    aligned = np.take_along_axis(paint, aligned_rows, axis=0).mean(axis=1)
    profile = uniform_filter1d(aligned, max(5, round(0.026 * height)))
    peak = int(profile.argmax())
    cutoff = max(0.24, 0.44 * profile[peak])
    outside = np.flatnonzero(profile < cutoff)
    left = outside[outside < peak]
    right = outside[outside > peak]
    top = int(left[-1] + 1) if left.size else 0
    bottom = int(right[0] - 1) if right.size else height - 1
    middle = intercept + slope * (width - 1) / 2
    if not 0.035 * height < bottom - top < 0.24 * height or abs(peak - middle) > 0.08 * height:
        return None
    margin = 0.024 * height
    return (row >= top + shift - margin) & (row <= bottom + shift + margin)


def road_leaf_mask(rgb, gray, filtered_rgb, sensitivity, *, require_paint):
    """Use surface detail to separate road paint from smoother leaf blades."""
    light, red, warmth = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
    scale = np.clip(max(gray.shape) / 1024, 0.65, 2)
    intensity = gray.astype(np.float32)
    residual = np.abs(intensity - cv2.GaussianBlur(intensity, (0, 0), 1.1 * scale))
    texture = cv2.GaussianBlur(residual, (0, 0), 2.0 * scale)
    paint = (warmth >= 145) & (light >= 160) & (light < 213) & (red < 138) & (texture >= 6.0)
    band = painted_band(paint)
    if band is None:
        vertical = painted_band(paint.T)
        band = vertical.T if vertical is not None else None
    if band is None and require_paint:
        return None

    neutral = (warmth <= 135) & (red <= 141)
    background_light = np.median(light[neutral]) if neutral.any() else 128
    background_warmth = np.median(warmth[neutral]) if neutral.any() else 129
    light_cutoff = np.clip(background_light + 35 - sensitivity, 140, 181)
    warmth_cutoff = np.clip(background_warmth + 9 - 0.35 * sensitivity, 133, 149)
    smooth_light, _, smooth_warmth = cv2.split(cv2.cvtColor(filtered_rgb, cv2.COLOR_RGB2LAB))
    leaf = (smooth_light >= light_cutoff) & (smooth_warmth >= warmth_cutoff)
    if band is not None:
        texture_limit = 5.8 + 0.04 * sensitivity
        texture_limit = texture_limit + 0.13 * np.maximum(smooth_light.astype(np.float32) - 200, 0)
        smooth_leaf = (texture <= texture_limit) & (smooth_light >= 173 - 0.4 * sensitivity)
        leaf &= ~band | smooth_leaf
    score = np.uint8(np.clip(texture * 12, 0, 255))
    return ThresholdResult(leaf.astype(np.uint8) * 255, ROAD_LEAVES,
                           score=score, score_label="표면 질감 · 밝을수록 거친 영역")


def small_leaf_mask(rgb, gray, filtered_rgb, sensitivity):
    """Find warm foliage and small bright details on a light, neutral surface."""
    if min(gray.shape) < 96:
        return None
    raw_lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    light, red, warmth = cv2.split(cv2.cvtColor(filtered_rgb, cv2.COLOR_RGB2LAB).astype(np.int16))
    background_a = int(np.bincount(raw_lab[:, :, 1].ravel()).argmax())
    background_b = int(np.bincount(raw_lab[:, :, 2].ravel()).argmax())
    neutral = (np.abs(red - background_a) <= 4) & (np.abs(warmth - background_b) <= 4)
    if np.mean(neutral) < 0.23:
        return None
    background_light = np.median(light[neutral])
    warm = (warmth >= background_b + 6) & (light >= background_light - 28)
    if background_light < 145 or not 0.12 <= np.mean(warm) <= 0.72:
        return None

    smoothed = cv2.GaussianBlur(gray, (3, 3), 0.6)
    response = top_hat(smoothed, 9)
    short_response = top_hat(smoothed, 5)
    pale = (
        (warmth >= background_b + 3) & (response >= 9)
        & (short_response >= 3) & (light >= background_light - 7)
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats((pale & ~warm).astype(np.uint8), connectivity=8)
    sizes = stats[1:, cv2.CC_STAT_AREA]
    if np.count_nonzero((sizes >= 4) & (sizes <= 120)) < 8:
        return None

    warmth_offset = 0.2 * sensitivity
    light_offset = 0.35 * sensitivity
    warm = (warmth >= background_b + 6 - warmth_offset) & (light >= background_light - 28 - light_offset)
    pale = (
        (warmth >= background_b + 3 - warmth_offset) & (response >= max(4, 9 - light_offset))
        & (short_response >= 3) & (light >= background_light - 7 - light_offset)
    )
    mask = (warm | pale).astype(np.uint8) * 255
    return ThresholdResult(mask, SMALL_LEAVES, score=response, score_label="국소 밝기 · White top-hat")


def dark_surface_marks(plane, sensitivity, min_area, *, automatic):
    """Keep bright markings enclosed by a large dark surface."""
    cutoff = int(np.clip(otsu_threshold(plane) - sensitivity, 0, 255))
    dark = plane <= cutoff
    count, surface_labels, surfaces, _ = cv2.connectedComponentsWithStats(
        dark.astype(np.uint8), connectivity=8,
    )
    blank = ThresholdResult(np.zeros_like(plane), DARK_SURFACE_MARKS, cutoff)
    if count <= 1:
        return None if automatic else blank
    largest = int(surfaces[1:, cv2.CC_STAT_AREA].argmax()) + 1
    surface_area = int(surfaces[largest, cv2.CC_STAT_AREA])
    if surface_area < 0.08 * plane.size:
        return None if automatic else blank
    surface = surface_labels == largest
    dark_low, surface_level, dark_high = np.percentile(plane[surface], (10, 50, 90))
    if automatic:
        frame = np.concatenate((plane[0], plane[-1], plane[:, 0], plane[:, -1]))
        # Auto requires a coherent near-black surface against a bright surround.
        if (dark_high > 85 or dark_high - dark_low > 48
                or np.mean(frame > cutoff) < 0.80 or np.median(frame) - dark_high < 48):
            return None
    enclosed = binary_fill_holes(surface)
    holes = enclosed & ~surface
    total, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
    areas = stats[:, cv2.CC_STAT_AREA]
    candidates = np.flatnonzero((areas >= min_area) & (areas <= 0.025 * surface_area))
    candidates = candidates[candidates > 0]
    cutoff_mark = max(cutoff + 16, surface_level + 48)
    kept = np.zeros(total, dtype=bool)
    for index in candidates:
        x, y, w, h = stats[index, :4]
        box = np.s_[y:y+h, x:x+w]
        values = plane[box][(labels[box] == index) & ~dark[box]]
        kept[index] = values.size >= min_area and np.median(values) >= cutoff_mark
    if kept.sum() >= 6:
        kept &= areas >= 0.20 * np.median(areas[kept])
    if automatic and (kept.sum() < 6 or areas[kept].sum() < 0.025 * surface_area):
        return None

    mask = (kept[labels] & ~dark).astype(np.uint8) * 255
    return ThresholdResult(mask, DARK_SURFACE_MARKS, cutoff, enclosed.astype(np.uint8) * 255,
                           "분석 범위 · 어두운 바탕 내부")


def foreground_mask(
    plane, filtered_rgb, mode, sensitivity, *, automatic_color=True,
    fixed_threshold=110, polarity=AUTO, local_size=None, local_offset=8, min_area=35,
):
    """Build a binary mask and expose the score used for thresholding."""
    if mode == BACKGROUND:
        result = background_threshold(filtered_rgb, sensitivity)
        return result if result is not None else ThresholdResult(np.zeros_like(plane), BACKGROUND)
    if mode == DARK_SURFACE_MARKS:
        return dark_surface_marks(plane, sensitivity, min_area, automatic=False)
    if mode == HW5:
        return ThresholdResult(binary_threshold(plane, 110), HW5, 110)
    if mode == MANUAL:
        dark = polarity == DARK_FOREGROUND
        name = DARK_FOREGROUND if dark else LIGHT_FOREGROUND
        return ThresholdResult(binary_threshold(plane, fixed_threshold, dark=dark),
                               f"고정 임계값 · {name}", fixed_threshold)
    if mode == TOPHAT:
        response = top_hat(plane, local_size or 31)
        cutoff = int(np.clip(otsu_threshold(response) - sensitivity, 0, 255))
        return ThresholdResult(binary_threshold(response, cutoff), TOPHAT, cutoff,
                               response, "White top-hat 응답")

    border = np.ones(plane.shape, dtype=bool)
    band = max(1, min(plane.shape) // 24)
    border[band:-band, band:-band] = False
    background_plane = plane[border]
    background_level = np.median(background_plane)
    global_threshold = otsu_threshold(plane)
    dark_objects = mode == DARK or (mode in (AUTO, LOCAL) and background_level > global_threshold)
    if mode == LOCAL:
        if polarity != AUTO:
            dark_objects = polarity == DARK_FOREGROUND
        window = local_size or max(3, 2 * round(min(plane.shape) / 16) + 1)
        contrast = max(2, local_offset - sensitivity)
        flag = cv2.THRESH_BINARY_INV if dark_objects else cv2.THRESH_BINARY
        mask = cv2.adaptiveThreshold(
            plane, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, flag,
            window, contrast if dark_objects else -contrast,
        )
        return ThresholdResult(mask, LOCAL)

    offset = sensitivity if dark_objects else -sensitivity
    gray_cutoff = int(np.clip(global_threshold + offset, 0, 255))
    gray_mask = binary_threshold(plane, gray_cutoff, dark=dark_objects)
    gray_result = ThresholdResult(gray_mask, DARK if dark_objects else BRIGHT, gray_cutoff)
    if mode in (BRIGHT, DARK) or (mode == AUTO and not automatic_color):
        return gray_result

    lab = cv2.cvtColor(filtered_rgb, cv2.COLOR_RGB2LAB)
    difference = color_difference(lab, border)
    color_cutoff = max(12, otsu_threshold(difference), np.percentile(difference[border], 85) + 5)
    cutoff = int(np.clip(color_cutoff - sensitivity, 0, 255))
    color_mask = binary_threshold(difference, cutoff)
    color_result = ThresholdResult(color_mask, COLOR, cutoff, difference, "배경과의 Lab 색 차이")
    if mode == COLOR:
        return color_result

    base_color = difference > color_cutoff
    color_fraction = np.mean(base_color)
    if mode == AUTO and color_fraction < 0.002:
        return gray_result

    low, high = np.percentile(background_plane, (10, 90))
    base_gray = plane <= global_threshold if dark_objects else plane > global_threshold
    uneven_light = (
        not dark_objects and high - low >= 45
        and global_threshold - background_level <= 24
        and 0.25 <= np.mean(base_gray) <= 0.80
        and color_fraction <= 0.07
    )
    if mode == LEAVES or uneven_light:
        window = local_size or default_leaf_window(plane.shape)
        local, candidate, response, leaf_cutoff = leaf_candidates(plane, window, sensitivity)
        if mode == LEAVES or (local.any() and credible_leaf_additions(color_mask, candidate, min_area)):
            combined = cv2.bitwise_or(color_mask, local)
            return ThresholdResult(combined, LEAF_COMBINED, None, response,
                                   f"White top-hat 응답 (후보 기준 {leaf_cutoff})")

    if high - low < 42 and abs(background_level - global_threshold) > 28:
        shared_pixels = np.count_nonzero(base_gray & base_color)
        if shared_pixels >= 0.8 * np.count_nonzero(base_color) and np.mean(base_gray) < 0.2:
            return ThresholdResult(cv2.bitwise_or(gray_mask, color_mask), OTSU_COLOR,
                                   None, difference, "배경과의 Lab 색 차이")
    return color_result
