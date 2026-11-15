"""HW#5 filtering and labeling extended to varied, uploaded object photos."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

from shape_detection import (
    WatershedTrace, detect_circles, detect_rods, distance_map, edge_strength,
    split_at_visible_seams, split_by_color, split_by_distance, split_by_leaf_tone, split_dense_leaves,
)
from small_objects import EdgeRefinement, refine_small_objects

from segmentation import (
    AUTO, AUTO_CHANNEL, COLOR, DARK_SURFACE_MARKS, FIXED_CHANNEL_MODES, GRAY, LEAF_COMBINED, LEAVES,
    LOW_CONTRAST, MEDIAN, OTSU_COLOR, ROAD_LEAVES, SMALL_LEAVES, background_threshold,
    dark_surface_marks, fine_leaf_regions, foreground_mask, road_leaf_mask, select_channel,
    small_leaf_mask, smooth,
)

OPEN_CLOSE = "열기 + 닫기"
OPEN = "열기"
CLOSE = "닫기"
ERODE = "침식"
DILATE = "팽창"
NO_MORPH = "형태학 처리 없음"
MORPH_MODES = (OPEN_CLOSE, OPEN, CLOSE, ERODE, DILATE, NO_MORPH)

CONNECTED = "연결 성분"
WATERSHED = "거리 변환 + Watershed"
MARKER_WATERSHED = "마커 Watershed (거리·경계)"
TONE_WATERSHED = "색조 마커 + Watershed"
COLOR_SPLIT = "색상 분리 + Watershed"
CIRCLES = "원형 경계 (Hough)"
RODS = "막대 중심선 (Hough)"
COUNT_MODES = (AUTO, CONNECTED, MARKER_WATERSHED, WATERSHED, COLOR_SPLIT, CIRCLES, RODS)

MAX_SIDE = 1024
DEFAULT_MIN_AREA = 35
ANALYSIS_SIZES = (MAX_SIDE, 1600, 2048)
CONTOUR_COLOR = (26, 224, 164)
SQUARE = np.ones((3, 3), dtype=np.uint8)


@dataclass(frozen=True)
class Measurement:
    number: int
    center_x: float
    center_y: float
    area: int | None = None
    radius: int | None = None
    length: float | None = None


@dataclass(frozen=True)
class CountingResult:
    count: int
    mask: np.ndarray
    annotated: np.ndarray
    method: str
    counting_method: str
    grayscale: np.ndarray
    filtered: np.ndarray
    binary: np.ndarray
    cleaned: np.ndarray
    channel: np.ndarray
    channel_name: str
    score: np.ndarray | None
    score_name: str
    threshold: int | None
    labels: np.ndarray
    measurements: tuple[Measurement, ...]
    fine_details: np.ndarray | None = None
    edge_refinement: EdgeRefinement | None = None
    watershed: WatershedTrace | None = None
    effective_min_area: int = DEFAULT_MIN_AREA
    background: np.ndarray | None = None
    recovered: np.ndarray | None = None


def clean_mask(binary, operation=OPEN_CLOSE, size=3):
    """Apply the selected erosion and dilation sequence."""
    if operation == NO_MORPH or size == 1:
        return binary
    square = np.ones((size, size), dtype=np.uint8)
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    if operation in (OPEN, OPEN_CLOSE, ERODE):
        binary = cv2.erode(binary, square, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if operation in (OPEN, OPEN_CLOSE, DILATE):
        binary = cv2.dilate(binary, square)
    if operation in (CLOSE, OPEN_CLOSE):
        binary = cv2.dilate(binary, ellipse)
        binary = cv2.erode(binary, ellipse)
    return binary


def connected_regions(mask, min_area, connectivity=4, *, keep_border=False):
    """Label regions and reject tiny specks and broad frame edges."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=connectivity)
    height, width = mask.shape
    kept = np.zeros(count, dtype=np.int32)
    for label in range(1, count):
        x, y, box_width, box_height, area = stats[label]
        if area < min_area or area >= 0.7 * mask.size:
            continue
        edge_x = x == 0 or x + box_width == width
        edge_y = y == 0 or y + box_height == height
        broad_corner = area > 0.002 * mask.size and (
            box_width > 0.08 * width or box_height > 0.08 * height
        )
        if not keep_border and (
            (box_width == width and box_height == height) or (edge_x and edge_y and broad_corner)
        ):
            continue
        kept[label] = label
    return kept[labels]


def circle_mask(circles, shape):
    mask = np.zeros(shape, dtype=np.uint8)
    for x, y, radius in circles:
        cv2.circle(mask, (x, y), radius, 255, cv2.FILLED)
    return mask


def choose_counting_method(gray, hsv, labels, min_area, connectivity=4, trace=None):
    """Use a geometry model only when it explains the foreground mask well."""
    foreground = labels > 0
    areas = np.bincount(labels.ravel())[1:]
    num_regions = np.count_nonzero(areas)
    if num_regions == 0:
        return CONNECTED, labels

    short_side = min(gray.shape)
    if np.mean(foreground) < 0.22:
        radius = np.percentile(distance_map(foreground)[foreground], 90)
        if radius < max(2.5, 0.021 * short_side):
            rods, coverage = detect_rods(foreground)
            if len(rods) >= max(2, num_regions) and coverage >= 0.73:
                return RODS, rods

    if areas.max() > 0.22 * areas.sum() and np.mean(hsv[:, :, 1][foreground] >= 65) < 0.35:
        circles = detect_circles(gray, min_area)
        if len(circles) > num_regions:
            disks = circle_mask(circles, gray.shape) > 0
            overlap = np.count_nonzero(disks & foreground)
            if overlap >= 0.72 * areas.sum() and overlap >= 0.60 * np.count_nonzero(disks):
                return CIRCLES, circles

    color_labels = split_by_color(hsv, labels, min_area, connectivity=connectivity)
    if not np.array_equal(color_labels, labels):
        separated = split_by_distance(color_labels, min_area, connectivity=connectivity, trace=trace)
        return COLOR_SPLIT, separated

    separated = split_by_distance(
        labels, min_area, conservative=True, connectivity=connectivity, trace=trace,
    )
    if not np.array_equal(separated, labels):
        return WATERSHED, separated
    return CONNECTED, labels


def put_number(canvas, number, x, y):
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = str(number)
    (width, _), _ = cv2.getTextSize(text, font, 0.47, 1)
    x = max(0, min(int(x), canvas.shape[1] - width - 2))
    y = max(0, min(int(y), canvas.shape[0] - 1))
    cv2.putText(canvas, text, (x, y), font, 0.47, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, text, (x, y), font, 0.47, (255, 255, 255), 1, cv2.LINE_AA)


def annotate_regions(canvas, labels):
    # Morphological boundary extraction from chapter 5: A minus erosion(A).
    regions = [
        (bounds, label)
        for label, bounds in enumerate(ndi.find_objects(labels), start=1)
        if bounds is not None
    ]
    regions.sort(key=lambda item: (item[0][0].start, item[0][1].start))
    ordered_labels = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    measurements = []
    for number, (bounds, label) in enumerate(regions, start=1):
        region = (labels[bounds] == label).astype(np.uint8)
        inner = cv2.erode(region, SQUARE, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        canvas[bounds][region > inner] = CONTOUR_COLOR
        y, x = (axis.start for axis in bounds)

        moments = cv2.moments(region, binaryImage=True)
        area = int(moments["m00"])
        center_x = x + moments["m10"] / area
        center_y = y + moments["m01"] / area
        text_y = y - 4 if y >= 17 else y + 15
        text_width = 10 * len(str(number))
        underneath = labels[max(0, text_y - 12):text_y + 2, x:x + text_width]
        if np.any((underneath > 0) & (underneath != label)):
            put_number(canvas, number, center_x - text_width // 2, center_y + 5)
        else:
            put_number(canvas, number, x, text_y)
        measurements.append(Measurement(number, center_x, center_y, area=area))
        ordered_labels[label] = number
    return ordered_labels[labels], measurements


def count_objects(
    rgb, mode=AUTO, sensitivity=0, min_area=DEFAULT_MIN_AREA, split_touching=None, *,
    blur=MEDIAN, morphology=OPEN_CLOSE, count_method=AUTO,
    channel=AUTO_CHANNEL, filter_size=5, morph_size=3, connectivity=4,
    fixed_threshold=110, polarity=AUTO, local_size=None, local_offset=8,
    max_side=MAX_SIDE, marker_prominence=1.0,
):
    """Process an RGB upload, then return the measured objects and each stage."""
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8")
    if any(size < 1 or size % 2 == 0 for size in (filter_size, morph_size)):
        raise ValueError("Filter and morphology sizes must be positive odd numbers")
    if local_size is not None and (local_size < 3 or local_size % 2 == 0):
        raise ValueError("The local window must be odd and at least 3")
    if min_area < 1 or max_side < 1 or marker_prominence <= 0:
        raise ValueError("Minimum area, maximum side, and marker prominence must be positive")

    height, width = rgb.shape[:2]
    scale = min(1, max_side / max(height, width))
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    selected_channel = GRAY if channel == AUTO_CHANNEL or mode in FIXED_CHANNEL_MODES else channel
    plane = select_channel(rgb, gray, selected_channel)
    filtered = smooth(plane, blur, filter_size)
    filtered_rgb = smooth(rgb, blur, filter_size)
    base_mode = AUTO if mode in (LOW_CONTRAST, ROAD_LEAVES) else mode
    thresholded = foreground_mask(
        filtered, filtered_rgb, base_mode, sensitivity, automatic_color=channel == AUTO_CHANNEL,
        fixed_threshold=fixed_threshold, polarity=polarity, local_size=local_size,
        local_offset=local_offset, min_area=min_area,
    )
    if mode == ROAD_LEAVES or (
        mode == AUTO and channel == AUTO_CHANNEL and thresholded.method in (COLOR, LEAF_COMBINED)
    ):
        # A small filter keeps the tips and boundaries used to separate packed leaves.
        road_blur = min(3, filter_size) if blur == MEDIAN and filter_size == 5 else filter_size
        road_rgb = filtered_rgb if road_blur == filter_size else smooth(rgb, blur, road_blur)
        road = road_leaf_mask(rgb, gray, road_rgb, sensitivity, require_paint=mode != ROAD_LEAVES)
        if road is not None:
            thresholded = road
            filtered = smooth(plane, blur, road_blur)
    if (
        mode in (AUTO, LEAVES) and channel == AUTO_CHANNEL
        and thresholded.method in (COLOR, LEAF_COMBINED) and max(gray.shape) <= 640
    ):
        leaf_blur = 3 if blur == MEDIAN and filter_size == 5 else filter_size
        leaf_rgb = filtered_rgb if leaf_blur == filter_size else smooth(rgb, blur, leaf_blur)
        small = small_leaf_mask(rgb, gray, leaf_rgb, sensitivity)
        if small is not None:
            thresholded = small
            filtered = smooth(plane, blur, leaf_blur)
    cleaned = labels = None
    original_method = thresholded.method
    if mode == AUTO and channel == AUTO_CHANNEL and thresholded.method not in (ROAD_LEAVES, SMALL_LEAVES):
        marks = dark_surface_marks(filtered, sensitivity, min_area, automatic=True)
        if marks is not None:
            thresholded = marks
        else:
            base_cleaned = clean_mask(thresholded.mask, morphology, morph_size)
            base_labels = connected_regions(base_cleaned, min_area, connectivity)
            corrected = background_threshold(
                filtered_rgb, sensitivity, baseline=thresholded, accepted=base_labels, min_area=min_area,
                connectivity=connectivity,
            )
            if corrected is None:
                cleaned, labels = base_cleaned, base_labels
            else:
                thresholded = corrected
                if corrected.recovered is not None:
                    # Existing objects already passed the requested morphology and size filter.
                    recovered = clean_mask(corrected.recovered, morphology, morph_size)
                    cleaned = cv2.bitwise_or((base_labels > 0).astype(np.uint8) * 255, recovered)

    small_leaves = thresholded.method == SMALL_LEAVES
    dense_leaves = thresholded.method in (ROAD_LEAVES, SMALL_LEAVES)
    printed_marks = thresholded.method == DARK_SURFACE_MARKS
    if small_leaves:
        if min_area == DEFAULT_MIN_AREA:
            min_area = max(8, round(DEFAULT_MIN_AREA * (max(gray.shape) / MAX_SIDE) ** 2))
        if morphology == OPEN_CLOSE and morph_size == 3:
            morphology = NO_MORPH
    if cleaned is None:
        cleaned = clean_mask(thresholded.mask, morphology, morph_size)
    if labels is None:
        labels = connected_regions(cleaned, min_area, connectivity, keep_border=dense_leaves)

    detail_method = original_method if thresholded.recovered is not None else thresholded.method
    fine_details = None
    if (
        mode in (AUTO, LEAVES) and channel == AUTO_CHANNEL
        and detail_method in (COLOR, LEAF_COMBINED)
        and blur == MEDIAN and filter_size >= 5 and morphology == OPEN_CLOSE and morph_size == 3
    ):
        details = fine_leaf_regions(
            rgb, gray, labels > 0, detail_method, sensitivity, min_area, connectivity,
            filtered=filtered, local_size=local_size,
        )
        if details is not None:
            detail_labels = connected_regions(details.astype(np.uint8), min_area, connectivity)
            added = detail_labels > 0
            if added.any():
                labels[added] = detail_labels[added] + int(labels.max())
                fine_details = added.astype(np.uint8) * 255

    if split_touching is not None and count_method == AUTO:
        count_method = WATERSHED if split_touching else CONNECTED

    trace = None
    if count_method in (AUTO, COLOR_SPLIT, WATERSHED, MARKER_WATERSHED):
        trace = WatershedTrace(np.zeros(gray.shape, np.float32), np.zeros(gray.shape, np.int32))
    selected = count_method
    objects = labels
    if printed_marks and count_method == AUTO:
        selected = CONNECTED
    elif dense_leaves and count_method in (AUTO, MARKER_WATERSHED):
        objects = split_dense_leaves(
            labels > 0, gray, min_area, connectivity=connectivity,
            prominence=marker_prominence, trace=trace,
        )
        selected = MARKER_WATERSHED
    elif count_method == AUTO and thresholded.method == LEAF_COMBINED:
        objects = split_by_distance(
            labels, min_area, conservative=True, connectivity=connectivity, max_solidity=0.90, trace=trace,
        )
        selected = CONNECTED if np.array_equal(objects, labels) else WATERSHED
    elif count_method in (AUTO, COLOR_SPLIT):
        hsv = cv2.cvtColor(filtered_rgb, cv2.COLOR_RGB2HSV)
        if count_method == AUTO:
            selected, objects = choose_counting_method(plane, hsv, labels, min_area, connectivity, trace)
        else:
            color_labels = split_by_color(hsv, labels, min_area, connectivity=connectivity)
            objects = split_by_distance(color_labels, min_area, connectivity=connectivity, trace=trace)
    elif count_method == CIRCLES:
        objects = detect_circles(plane, min_area)
    elif count_method == RODS:
        objects, _ = detect_rods(labels > 0)
    elif count_method == WATERSHED:
        objects = split_by_distance(labels, min_area, connectivity=connectivity, trace=trace)
    elif count_method == MARKER_WATERSHED:
        objects = split_at_visible_seams(labels, gray, min_area, connectivity=connectivity, trace=trace)
        objects = split_by_distance(
            objects, min_area, connectivity=connectivity, gradient=edge_strength(gray),
            prominence=marker_prominence, trace=trace,
        )

    refinement = None
    if selected not in (CIRCLES, RODS):
        if count_method == AUTO and not (dense_leaves or printed_marks):
            separated = split_at_visible_seams(objects, gray, min_area, connectivity=connectivity, trace=trace)
            if not np.array_equal(objects, separated):
                selected, objects = MARKER_WATERSHED, separated
        if count_method in (AUTO, MARKER_WATERSHED) and detail_method in (COLOR, LEAF_COMBINED):
            separated = split_by_leaf_tone(objects, rgb, min_area, connectivity=connectivity, trace=trace)
            if not np.array_equal(objects, separated):
                selected, objects = TONE_WATERSHED, separated
        automatic_edges = count_method == AUTO and mode == AUTO and detail_method == OTSU_COLOR
        if automatic_edges or mode == LOW_CONTRAST:
            refinement = refine_small_objects(gray, objects, min_area, automatic=automatic_edges)
            if refinement is not None:
                objects = refinement.labels

    overlay = rgb.copy()
    numbered = labels
    measurements = []
    if selected == CIRCLES:
        mask = circle_mask(objects, gray.shape)
        for number, (x, y, radius) in enumerate(sorted(objects, key=lambda c: (c[1], c[0])), 1):
            cv2.circle(overlay, (x, y), radius, CONTOUR_COLOR, 2, cv2.LINE_AA)
            put_number(overlay, number, x - 6, y + 5)
            measurements.append(Measurement(number, x, y, radius=radius))
    elif selected == RODS:
        mask = (labels > 0).astype(np.uint8) * 255 if objects else np.zeros_like(gray)
        ordered = sorted(objects, key=lambda line: min(line[0][1], line[1][1]))
        for number, (start, end) in enumerate(ordered, 1):
            cv2.line(overlay, start, end, CONTOUR_COLOR, 2, cv2.LINE_AA)
            put_number(overlay, number, *min((start, end), key=lambda point: point[1]))
            x = (start[0] + end[0]) / 2
            y = (start[1] + end[1]) / 2
            length = float(np.hypot(start[0] - end[0], start[1] - end[1]))
            measurements.append(Measurement(number, x, y, length=length))
    else:
        numbered, measurements = annotate_regions(overlay, objects)
        mask = (numbered > 0).astype(np.uint8) * 255

    return CountingResult(
        len(measurements), mask, overlay, thresholded.method, selected,
        gray, filtered, thresholded.mask, cleaned, plane, selected_channel,
        thresholded.score, thresholded.score_label, thresholded.cutoff,
        numbered, tuple(measurements),
        fine_details, refinement, trace if trace is not None and trace.markers.any() else None,
        effective_min_area=min_area,
        background=thresholded.background, recovered=thresholded.recovered,
    )
