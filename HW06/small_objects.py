"""Recover low-contrast pieces from their outer edges and small circular rims."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class EdgeRefinement:
    labels: np.ndarray
    edges: np.ndarray
    accepted: np.ndarray
    added: int
    merged: int


def closed_outlines(gray, background, typical_area, min_area):
    """Find filled contours at two smoothing scales and two gap widths."""
    edges = np.zeros(gray.shape, np.uint8)
    contours = []
    scale = float(np.clip(np.sqrt(typical_area) / 20, 0.8, 2))
    minimum = max(min_area, 0.20 * typical_area)
    maximum = min(0.065 * gray.size, 2.6 * typical_area)
    high = 50
    for scale_index, sigma in enumerate((1.25 * scale, 1.8 * scale)):
        smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
        dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        magnitude = cv2.magnitude(dx, dy)
        samples = magnitude[background] if background.any() else magnitude.ravel()
        high = float(np.clip(1.55 * np.percentile(samples, 95), 34, 130))
        canny = cv2.Canny(smooth, 0.42 * high, high, L2gradient=True)
        edges |= canny
        for gap in (3, 5):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
            closed = cv2.morphologyEx(canny, cv2.MORPH_CLOSE, kernel)
            outlines, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for outline in outlines:
                x, y, width, height = cv2.boundingRect(outline)
                area = cv2.contourArea(outline)
                if not minimum <= area <= maximum or area < 0.34 * width * height:
                    continue
                if min(width, height) < max(5, 0.35 * np.sqrt(typical_area)):
                    continue
                hull = cv2.contourArea(cv2.convexHull(outline))
                if area < 0.62 * hull:
                    continue
                pixels = np.zeros((height, width), np.uint8)
                cv2.drawContours(pixels, [outline - (x, y)], -1, 1, cv2.FILLED)
                box = (slice(y, y + height), slice(x, x + width))
                tight = gap == 3 and area >= 0.73 * hull and area >= 0.45 * width * height
                contours.append((box, pixels > 0, tight, scale_index))
    return edges, contours, high


def small_rims(gray, edges, typical_area, min_area, edge_threshold):
    """Check a narrow radius range and confirm support around the perimeter."""
    typical_radius = np.sqrt(typical_area / np.pi)
    low_radius = max(3, int(np.ceil(np.sqrt(min_area / np.pi))), round(0.55 * typical_radius))
    high_radius = min(round(1.65 * typical_radius), min(gray.shape) // 4)
    if high_radius <= low_radius or not edges.any():
        return
    proposals = []
    for smooth_radius, step in ((9, 1.25), (7, 1.2)):
        sigma = float(np.clip(typical_radius / smooth_radius, 0.85, 2.3))
        smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
        circles = cv2.HoughCircles(
            smooth, cv2.HOUGH_GRADIENT_ALT, step, max(5, 0.85 * typical_radius),
            param1=float(np.clip(2.0 * edge_threshold, 55, 160)), param2=0.77,
            minRadius=low_radius, maxRadius=high_radius,
        )
        if circles is not None:
            proposals.extend(np.rint(circles[0]).astype(int))
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    edge_distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
    for x, y, radius in proposals:
        if x - radius < 0 or y - radius < 0 or x + radius >= gray.shape[1] or y + radius >= gray.shape[0]:
            continue
        ring_x = np.rint(x + radius * np.cos(angles)).astype(int)
        ring_y = np.rint(y + radius * np.sin(angles)).astype(int)
        if np.mean(edge_distance[ring_y, ring_x] <= max(2, 0.16 * radius)) < 0.56:
            continue
        disk = np.zeros((2 * radius + 1, 2 * radius + 1), np.uint8)
        cv2.circle(disk, (radius, radius), radius, 1, cv2.FILLED)
        yield (slice(y - radius, y + radius + 1), slice(x - radius, x + radius + 1)), disk > 0


def refine_small_objects(gray, labels, min_area, *, automatic=False):
    """Consolidate fragments inside one rim and restore independently enclosed pieces."""
    areas = np.bincount(labels.ravel())
    foreground_areas = areas[1:][areas[1:] > 0]
    if min(gray.shape) < 16:
        return None
    if automatic and (foreground_areas.size < 5 or np.mean(labels > 0) > 0.24):
        return None
    typical_area = float(np.median(foreground_areas)) if foreground_areas.size else 4 * min_area
    roi = (slice(None), slice(None))
    if automatic:
        # Estimate a broad search window from the well-supported objects.
        reliable = areas[labels] >= 0.3 * typical_area
        rows, cols = np.where(reliable & (labels > 0))
        margin = round(2.1 * np.sqrt(typical_area))
        y0, y1 = np.percentile(rows, (1, 99)).astype(int)
        x0, x1 = np.percentile(cols, (1, 99)).astype(int)
        roi = (
            slice(max(0, y0 - margin), min(gray.shape[0], y1 + margin + 1)),
            slice(max(0, x0 - margin), min(gray.shape[1], x1 + margin + 1)),
        )
    working = labels[roi].copy()
    edge_map, outlines, threshold = closed_outlines(gray[roi], working == 0, typical_area, min_area)
    accepted = np.zeros(working.shape, np.uint8)
    mergers = {}
    for box, pixels, _, _ in outlines:
        votes = np.bincount(working[box][pixels], minlength=len(areas))
        covered = np.flatnonzero((votes[1:] >= 0.70 * areas[1:]) & (votes[1:] > 0)) + 1
        if covered.size < 2:
            continue
        sizes = areas[covered]
        footprint = np.count_nonzero(pixels)
        if (sizes.sum() > 1.6 * typical_area or sizes.min() > 0.33 * typical_area
                or footprint > 1.55 * typical_area):
            continue
        if votes[1:].sum() - votes[covered].sum() > 0.10 * footprint:
            continue
        group = tuple(covered)
        if group not in mergers or footprint < np.count_nonzero(mergers[group][1]):
            mergers[group] = box, pixels

    merged = 0
    for group, (box, pixels) in mergers.items():
        region = working[box]
        if not all(np.any(region == label) for label in group):
            continue
        members = np.isin(working, group)
        working[members] = group[0]
        region[pixels & (region == 0)] = group[0]
        accepted[box][pixels] = 255
        merged += len(group) - 1

    coverage = [np.zeros(working.shape, bool) for _ in range(2)]
    for box, pixels, tight, scale_index in outlines:
        if tight:
            coverage[scale_index][box] |= pixels
    proposed = [
        (box, pixels) for box, pixels, tight, scale_index in outlines
        if tight and (
            np.count_nonzero(pixels) >= 0.32 * typical_area
            or np.mean(coverage[1 - scale_index][box][pixels]) >= 0.65
        )
    ]
    proposed.extend(small_rims(gray[roi], edge_map, typical_area, min_area, threshold))
    added = 0
    for box, pixels in proposed:
        region = working[box]
        if np.mean(region[pixels] != 0) > 0.18:
            continue
        new_pixels = pixels & (region == 0)
        if np.count_nonzero(new_pixels) < min_area:
            continue
        region[new_pixels] = len(areas) + added
        accepted[box][new_pixels] = 255
        added += 1

    refined = labels.copy()
    refined[roi] = working
    edges = np.zeros(gray.shape, np.uint8)
    edges[roi] = edge_map
    candidates = np.zeros(gray.shape, np.uint8)
    candidates[roi] = accepted
    return EdgeRefinement(refined, edges, candidates, added, merged)
