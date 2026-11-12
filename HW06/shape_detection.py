"""Separate touching objects using region peaks, colors, or geometric cues."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima, skeletonize
from skimage.segmentation import watershed


@dataclass
class WatershedTrace:
    distance: np.ndarray
    markers: np.ndarray


def distance_map(mask):
    padded = np.pad(mask.astype(np.uint8), 1)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


def edge_strength(gray):
    smoothed = cv2.GaussianBlur(gray, (3, 3), 0.7)
    dx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1)
    return cv2.magnitude(dx, dy)


def split_dense_leaves(mask, gray, min_area, *, connectivity, prominence, trace):
    """Find seed points on the blades and use intensity edges between blades."""
    scale = np.clip(max(mask.shape) / 1024, 0.65, 2)
    distance = cv2.GaussianBlur(distance_map(mask), (0, 0), 0.85 * scale)
    neighbors = ndi.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    peaks = h_maxima(distance, 2.3 * scale * prominence) > 0
    markers, _ = ndi.label(peaks & (distance >= 2.6 * scale) & mask, structure=neighbors)
    gradient = edge_strength(cv2.GaussianBlur(gray, (0, 0), 0.85 * scale))
    elevation = -distance + 0.85 * scale * np.minimum(gradient / 20, 5)
    labels = watershed(elevation, markers, connectivity=neighbors, mask=mask, watershed_line=True)
    kept = np.bincount(labels.ravel()) >= min_area
    kept[0] = False
    trace.distance[:] = np.where(mask, distance, 0)
    trace.markers[:] = np.where(kept[markers], markers, 0)
    return np.where(kept[labels], labels, 0)


def split_by_distance(
    labels, min_area, *, conservative=False, connectivity=4, max_solidity=None,
    gradient=None, prominence=1.0, trace=None,
):
    """Use pronounced interior peaks as markers inside each component."""
    areas = np.bincount(labels.ravel())
    component_areas = areas[1:][areas[1:] > 0]
    typical_area = np.median(component_areas) if component_areas.size else 0
    minimum_region = max(2 * min_area, 80)
    if conservative and component_areas.size >= 4:
        minimum_region = max(minimum_region, 1.65 * typical_area)

    result = labels.copy()
    next_label = len(areas)
    neighborhood = ndi.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    for label, bounds in enumerate(ndi.find_objects(labels), start=1):
        if bounds is None or areas[label] < minimum_region:
            continue

        region = labels[bounds] == label
        contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = max(contours, key=cv2.contourArea)
        hull_area = cv2.contourArea(cv2.convexHull(outline))
        if hull_area == 0:
            continue
        solidity = cv2.contourArea(outline) / hull_area
        if max_solidity is not None and solidity >= max_solidity:
            continue
        nearly_convex = solidity >= 0.94
        if nearly_convex and component_areas.size >= 4:
            if areas[label] < 1.45 * typical_area or (conservative and solidity >= 0.97):
                continue

        filled = ndi.binary_fill_holes(region)
        use_filled = nearly_convex or filled.sum() <= 1.12 * areas[label]
        shape = filled if use_filled else region
        distance = cv2.GaussianBlur(distance_map(shape), (3, 3), 0.7)
        peak_height = distance.max()
        # Narrow regions and shallow bumps are poor split markers.
        if peak_height < 3:
            continue
        depth_fraction = 0.45 if nearly_convex else 0.18
        minimum_height = max(1.8, depth_fraction * peak_height)
        core_radius = max(2.5, 0.28 * peak_height)
        if gradient is not None:
            # Keep smaller touching objects eligible for their own seed.
            area_radius = np.sqrt(min_area / np.pi)
            minimum_height = min(minimum_height, max(1.8, 0.60 * area_radius))
            core_radius = min(core_radius, max(2.5, 0.70 * area_radius))
        minimum_height = max(1.2, prominence * minimum_height)
        prominent = h_maxima(distance, minimum_height) > 0
        cores = prominent & region & (distance >= core_radius)
        markers, marker_count = ndi.label(cores, structure=neighborhood)
        if marker_count < 2:
            continue

        cost = -distance
        if gradient is not None:
            edge = gradient[bounds]
            edge_scale = max(8, np.percentile(edge[region], 90))
            cost = cost + 0.5 * peak_height * np.clip(edge / edge_scale, 0, 1)
        parts = watershed(cost, markers, connectivity=neighborhood, mask=region, watershed_line=True)
        part_areas = np.bincount(parts.ravel(), minlength=marker_count + 1)
        child_minimum = max(min_area, 0.22 * typical_area) if conservative else min_area
        valid_parts = np.flatnonzero(part_areas[1:] >= child_minimum) + 1
        if len(valid_parts) < 2:
            continue
        if gradient is not None and len(valid_parts) < marker_count:
            # Reassign rejected seeds' pixels to the remaining objects.
            markers[~np.isin(markers, valid_parts)] = 0
            parts = watershed(cost, markers, connectivity=neighborhood, mask=region, watershed_line=True)

        roi = result[bounds]
        roi[region] = 0
        if trace is not None:
            trace.distance[bounds][region] = distance[region]
        for part in valid_parts:
            roi[parts == part] = next_label
            if trace is not None:
                trace.markers[bounds][markers == part] = next_label
            next_label += 1
    return result


def visible_seam(region, gray):
    """Find a narrow bright or dark line spanning a compact component."""
    if min(region.shape) < 14 or region.mean() < 0.66:
        return None
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.55)
    lower, upper = np.percentile(smooth[region], (25, 75))
    minimum_contrast = max(9, 0.85 * (upper - lower))
    candidates = []
    for axis, plane, inside in ((0, smooth, region), (1, smooth.T, region.T)):
        height, width = plane.shape
        step = int(np.clip(round(height * 0.085), 3, 6))
        first, last = round(height * 0.25), round(height * 0.75)
        middle = slice(round(width * 0.09), round(width * 0.91))
        center = plane[first:last, middle]
        before = plane[first - step:last - step, middle]
        after = plane[first + step:last + step, middle]
        supported = (
            inside[first:last, middle] & inside[first - step:last - step, middle]
            & inside[first + step:last + step, middle]
        )
        for contrast in (np.minimum(before, after) - center, center - np.maximum(before, after)):
            strong = supported & (contrast >= minimum_contrast)
            end_width = max(1, strong.shape[1] // 5)
            spans = (
                (strong.mean(axis=1) >= 0.85)
                & (strong[:, :end_width].mean(axis=1) >= 0.67)
                & (strong[:, -end_width:].mean(axis=1) >= 0.67)
            )
            scores = np.where(spans, (contrast * strong).mean(axis=1), 0)
            best = int(scores.argmax())
            if scores[best] > 0:
                candidates.append((scores[best], axis, first + best))
    return max(candidates, default=None)


def split_at_visible_seams(labels, gray, min_area, *, connectivity=4, trace=None):
    """Seed both sides of a visible seam when shape alone has one distance peak."""
    result = labels.copy()
    next_label = int(labels.max()) + 1
    neighborhood = ndi.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    for label, bounds in enumerate(ndi.find_objects(labels), start=1):
        if bounds is None:
            continue
        region = labels[bounds] == label
        seam = visible_seam(region, gray[bounds])
        if seam is None:
            continue
        _, axis, cut = seam
        working = region if axis == 0 else region.T
        upper = working.copy()
        upper[cut:] = False
        lower = working.copy()
        lower[:cut + 1] = False
        if min(upper.sum(), lower.sum()) < min_area:
            continue

        markers = np.zeros(working.shape, dtype=np.int32)
        for index, side in enumerate((upper, lower), start=1):
            markers.flat[distance_map(ndi.binary_fill_holes(side)).argmax()] = index
        distance = distance_map(ndi.binary_fill_holes(working))
        cost = -distance
        cost[cut] += 2 * distance.max()
        parts = watershed(cost, markers, mask=working, connectivity=neighborhood, watershed_line=True)
        if np.any(np.bincount(parts.ravel(), minlength=3)[1:] < min_area):
            continue

        if axis == 1:
            parts, distance, markers = parts.T, distance.T, markers.T
        roi = result[bounds]
        roi[region] = 0
        roi[parts == 1] = label
        roi[parts == 2] = next_label
        if trace is not None:
            trace.distance[bounds][region] = distance[region]
            trace.markers[bounds][markers == 1] = label
            trace.markers[bounds][markers == 2] = next_label
        next_label += 1
    return result


def leaf_tone_markers(region, lab, background_a, min_area, connectivity):
    """Find substantial light and brown cores on either side of a color boundary."""
    if not 0.38 < region.mean() < 0.86:
        return None
    kernel = np.ones((3, 3), np.uint8)
    inner = cv2.erode(region.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    inner_area = np.count_nonzero(inner)
    if inner_area < max(8 * min_area, 180):
        return None

    chroma = lab[:, :, 1]
    cutoff, _ = cv2.threshold(chroma[inner], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    markers = np.zeros(region.shape, np.int32)
    colors = []
    centers = []
    for index, band in enumerate((chroma <= cutoff - 1, chroma >= cutoff + 2), start=1):
        candidate = band & inner
        count, cores, stats, centroids = cv2.connectedComponentsWithStats(
            candidate.astype(np.uint8), connectivity=connectivity,
        )
        if count <= 1:
            return None
        largest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        area = stats[largest, cv2.CC_STAT_AREA]
        if area < max(2 * min_area, 0.20 * inner_area, 0.85 * np.count_nonzero(candidate)):
            return None
        core = cores == largest
        if distance_map(core).max() < 3.2:
            return None
        markers[core] = index
        colors.append(np.median(lab[core], axis=0))
        centers.append(centroids[largest])
    light, brown = colors
    if not (brown[1] - light[1] >= 9 and light[0] - brown[0] >= 25
            and light[1] <= background_a + 2 and brown[1] >= background_a + 5):
        return None
    if np.linalg.norm(centers[0] - centers[1]) < 0.29 * np.hypot(*region.shape):
        return None
    return markers


def split_by_leaf_tone(labels, rgb, min_area, *, connectivity=4, trace=None):
    """Use color markers where two warm objects overlap without a visible neck."""
    foreground = labels > 0
    if not 0.002 < np.mean(foreground) < 0.35:
        return labels
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0.75), cv2.COLOR_RGB2LAB)
    backdrop = np.median(lab[~foreground], axis=0)
    typical = np.median(lab[foreground], axis=0)
    if typical[0] - backdrop[0] < 22 or typical[2] - backdrop[2] < 16:
        return labels
    result = labels.copy()
    next_label = int(labels.max()) + 1
    neighborhood = ndi.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    areas = np.bincount(labels.ravel())
    for label, bounds in enumerate(ndi.find_objects(labels), start=1):
        if bounds is None or areas[label] < max(8 * min_area, 180):
            continue
        region = labels[bounds] == label
        local_lab = lab[bounds]
        markers = leaf_tone_markers(region, local_lab, backdrop[1], min_area, connectivity)
        if markers is None:
            continue
        distance = distance_map(ndi.binary_fill_holes(region))
        cost = -0.33 * distance / distance.max()
        for channel, weight in ((0, 0.45), (1, 1.0)):
            gradient = edge_strength(local_lab[:, :, channel])
            scale = max(8, np.percentile(gradient[region], 90))
            cost += weight * np.clip(gradient / scale, 0, 1)
        parts = watershed(cost, markers, connectivity=neighborhood, mask=region, watershed_line=True)
        if np.any(np.bincount(parts.ravel(), minlength=3)[1:] < min_area):
            continue
        roi = result[bounds]
        roi[region] = 0
        roi[parts == 1] = label
        roi[parts == 2] = next_label
        if trace is not None:
            trace.distance[bounds][region] = distance[region]
            trace.markers[bounds][markers == 1] = label
            trace.markers[bounds][markers == 2] = next_label
        next_label += 1
    return result


def hue_groups(hsv, foreground):
    """Estimate well-separated hues from the circular foreground histogram."""
    hue, saturation, _ = cv2.split(hsv)
    chromatic = foreground & (saturation >= 45)
    hist = np.bincount(hue[chromatic], minlength=180).astype(np.float32)
    smoothed = ndi.gaussian_filter1d(hist, sigma=2.2, mode="wrap")
    peaks = []
    for index in np.argsort(smoothed)[::-1]:
        if smoothed[index] < max(7, 0.09 * smoothed.max()):
            break
        neighbors = (index + np.arange(-3, 4)) % 180
        if smoothed[index] < smoothed[neighbors].max():
            continue
        if any(min(abs(int(index) - peak), 180 - abs(int(index) - peak)) < 16
               for peak in peaks):
            continue
        peaks.append(int(index))

    if len(peaks) < 2:
        return None, 0
    difference = np.abs(np.arange(180)[:, None] - np.asarray(peaks))
    nearest_hue = np.minimum(difference, 180 - difference).argmin(axis=1)
    groups = nearest_hue[hue].astype(np.int16)
    groups[~chromatic] = -1
    return groups, len(peaks)


def split_by_color(hsv, labels, min_area, *, connectivity=4):
    """Divide a connected blob when it contains sizable groups of different hues."""
    groups, group_count = hue_groups(hsv, labels > 0)
    if groups is None:
        return labels

    result = labels.copy()
    areas = np.bincount(labels.ravel())
    typical_area = np.median(areas[1:][areas[1:] > 0])
    next_label = len(areas)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for label, bounds in enumerate(ndi.find_objects(labels), start=1):
        if bounds is None or areas[label] < 2 * min_area:
            continue

        region = labels[bounds] == label
        local_groups = groups[bounds]
        hues = local_groups[region & (local_groups >= 0)]
        coverage = np.bincount(hues, minlength=group_count)
        significant = np.flatnonzero(coverage >= max(min_area, 0.08 * areas[label]))
        if len(significant) < 2 or coverage[significant].sum() < 0.65 * areas[label]:
            continue

        # A tiny hue patch along a seam should not become another object.
        min_patch = max(min_area, min(0.16 * typical_area, 0.055 * areas[label]))
        parts = []
        for hue_id in significant:
            group = (region & (local_groups == hue_id)).astype(np.uint8)
            group = cv2.morphologyEx(group, cv2.MORPH_OPEN, kernel)
            count, sublabels, stats, _ = cv2.connectedComponentsWithStats(group, connectivity=connectivity)
            parts.extend(
                sublabels == sublabel
                for sublabel in range(1, count)
                if stats[sublabel, cv2.CC_STAT_AREA] >= min_patch
            )
        if len(parts) < 2:
            continue

        roi = result[bounds]
        roi[region] = 0
        for part in parts:
            roi[part] = next_label
            next_label += 1
    return result


def circle_candidates(gray, min_area):
    """Find circular edges and suppress concentric or near-duplicate detections."""
    short_side = min(gray.shape)
    area_radius = int(np.ceil(np.sqrt(min_area / np.pi)))
    min_radius = max(4, round(short_side * 0.026), area_radius)
    max_radius = round(short_side * 0.21)
    if min_radius >= max_radius:
        return []

    blurred = cv2.GaussianBlur(gray, (5, 5), 1.25)
    dark, light = np.percentile(blurred, (2, 98))
    edge_threshold = float(np.clip(2 * (light - dark), 100, 240))
    found = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT_ALT, dp=1.5,
        minDist=max(6, round(short_side * 0.035)),
        param1=edge_threshold, param2=0.77,
        minRadius=min_radius, maxRadius=max_radius,
    )
    if found is None:
        return []

    circles = []
    for x, y, radius in sorted(found.reshape(-1, 3), key=lambda row: -row[2]):
        duplicate = any(
            np.hypot(x - cx, y - cy) < 0.65 * max(radius, other_radius)
            for cx, cy, other_radius in circles
        )
        if not duplicate:
            circles.append((round(float(x)), round(float(y)), round(float(radius))))
    return circles


def detect_circles(gray, min_area):
    """Normalize the analysis scale and return circles in the upload's coordinates."""
    if min(gray.shape) < 12 or np.ptp(gray) < 8:
        return []

    height, width = gray.shape
    portrait = height > width
    working = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE) if portrait else gray
    source_height, source_width = working.shape
    scale = min(3.0, 1024 / source_width) if source_width >= 256 else 1
    if scale != 1:
        size = (max(1, round(source_width * scale)), max(1, round(source_height * scale)))
        interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        working = cv2.resize(working, size, interpolation=interpolation)
    scale_x = working.shape[1] / source_width
    scale_y = working.shape[0] / source_height
    if scale > 1 or working.max() < 245:
        working = cv2.normalize(working, None, 0, 255, cv2.NORM_MINMAX)

    circles = circle_candidates(working, min_area * scale_x * scale_y)
    if not circles and working is not gray:
        return circle_candidates(gray, min_area)

    restored = []
    radius_scale = np.sqrt(scale_x * scale_y)
    for x, y, radius in circles:
        x = round((x + 0.5) / scale_x - 0.5)
        y = round((y + 0.5) / scale_y - 0.5)
        if portrait:
            x, y = y, height - 1 - x
        restored.append((x, y, max(1, round(radius / radius_scale))))
    return restored


def extend_line(start, end, skeleton_points, band, gap):
    """Extend a Hough segment over nearby collinear skeleton pixels."""
    length = np.linalg.norm(end - start)
    direction = (end - start) / length
    relative = skeleton_points - start
    lateral_distance = np.abs(relative[:, 0] * direction[1] - relative[:, 1] * direction[0])
    along_line = np.sort(relative[lateral_distance <= band] @ direction)
    runs = np.split(along_line, np.flatnonzero(np.diff(along_line) > gap) + 1)
    runs = [run for run in runs if run.size >= 2]
    if not runs:
        return start, end, direction, length

    run = max(runs, key=lambda values: min(length, values[-1]) - max(0, values[0]))
    return start + run[0] * direction, start + run[-1] * direction, direction, run[-1] - run[0]


def detect_rods(mask):
    """Trace long straight centerlines even when two rods cross."""
    short_side = min(mask.shape)
    min_length = max(16, round(short_side * 0.12))
    gap = max(4, round(short_side * 0.014))
    band = max(2.5, short_side * 0.0047)
    skeleton = skeletonize(mask > 0)
    found = cv2.HoughLinesP(
        skeleton.astype(np.uint8) * 255, 1, np.pi / 180,
        threshold=max(12, round(min_length / 3)), minLineLength=min_length, maxLineGap=gap,
    )
    if found is None:
        return [], 0.0

    rows, cols = np.where(skeleton)
    points = np.column_stack((cols, rows))
    candidates = []
    for segment in found.reshape(-1, 4):
        start, end = segment.reshape(2, 2).astype(float)
        candidates.append(extend_line(start, end, points, band, gap))

    kept = []
    same_direction = np.cos(np.deg2rad(4))
    for start, end, direction, length in sorted(candidates, key=lambda item: -item[-1]):
        if length < min_length:
            continue
        center = 0.5 * (start + end)
        for other_start, _, other_direction, other_length in kept:
            delta = center - other_start
            offset = abs(delta[0] * other_direction[1] - delta[1] * other_direction[0])
            if (abs(other_direction @ direction) > same_direction
                    and offset <= band + 1.5
                    and -gap <= delta @ other_direction <= other_length + gap):
                break
        else:
            kept.append((start, end, direction, length))

    lines = []
    support = np.zeros(mask.shape, dtype=np.uint8)
    for start, end, _, _ in kept:
        first = tuple(map(int, np.rint(start)))
        last = tuple(map(int, np.rint(end)))
        lines.append((first, last))
        cv2.line(support, first, last, 1, max(5, round(2 * band + 1)))
    coverage = np.count_nonzero(skeleton & (support > 0)) / np.count_nonzero(skeleton)
    return lines, coverage
