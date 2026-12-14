"""Localize the benchmark's colored boxes from the two supplied RGB views.

Camera calibration and the possible box dimensions come from the published
benchmark specification. Localization uses only rendered pixels and optional
previous vision estimates. Each estimate is a distinct visible instance.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


# Camera poses from cube_pick/sharpa.py and FOV from cube_pick/mixed_stacking.py.
_CAMERAS = (
    ((.48, -.65, .58), (.804, .594, 0.), (-.330, .447, .831)),
    ((-.50, -.55, .52), (.740, -.673, 0.), (.363, .399, .842)),
)
_FOV_Y = np.deg2rad(58.)
_SIZES = np.array([(edge, edge, height) for edge, height in
                   product((.050, .055, .060), (.055, .085))])
_CORNERS = _SIZES[:, None] * np.array(list(product((-.5, .5), repeat=3)))
_WORKSPACE_MIN = np.array([-.50, -.40, -.20])
_WORKSPACE_MAX = np.array([.50, .40, .45])


@dataclass(frozen=True)
class BoxPose:
    """An upright-box approximation in world meters, with image support."""

    color: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    confidence: float
    pixel_counts: tuple[int, int]


@dataclass(frozen=True)
class _Blob:
    center: np.ndarray  # (u, v), with pixel centers at integer coordinates.
    bounds: np.ndarray  # (u_min, v_min, u_max, v_max).
    count: int


@dataclass(frozen=True)
class _Camera:
    origin: np.ndarray
    axes: np.ndarray  # World-to-camera right, up, and forward vectors.
    focal: float
    half: float

    def coordinates(self, points):
        return (points - self.origin) @ self.axes.T

    def project(self, points):
        right, up, depth = np.moveaxis(self.coordinates(points), -1, 0)
        return self.half + self.focal * np.stack((right / depth, -up / depth), axis=-1)

    def ray(self, pixel):
        u, v = (pixel - self.half) / self.focal
        direction = np.array([u, -v, 1.]) @ self.axes
        return direction / np.linalg.norm(direction)


@lru_cache(maxsize=4)
def _calibration(resolution):
    focal = resolution / (2 * np.tan(_FOV_Y / 2))
    cameras = []
    for position, right, up in _CAMERAS:
        right = np.array(right) / np.linalg.norm(right)
        forward = -np.cross(right, up)
        forward /= np.linalg.norm(forward)
        axes = np.stack((right, np.cross(right, forward), forward))
        cameras.append(_Camera(np.array(position), axes, focal, (resolution - 1) / 2))
    return tuple(cameras)


def _masks(image):
    red, green, blue = np.moveaxis(image.astype(np.int16), -1, 0)
    return {
        "blue": (blue - green >= 17) & (green - red >= 13) & (blue - red >= 40),
        "orange": (red - green >= 26) & (green - blue >= 18),
        "purple": (red - green >= 24) & (blue - green >= 38) & (blue - red >= 10),
    }


def _blob(points):
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    return _Blob((lower + upper) / 2, np.r_[lower - .5, upper + .5], len(points))


def _components(mask, projected, min_pixels):
    labels, _ = ndimage.label(mask)
    blobs = []
    for label, region in enumerate(ndimage.find_objects(labels), start=1):
        v, u = np.nonzero(labels[region] == label)
        if len(u) < min_pixels:
            continue
        points = np.column_stack((u + region[1].start, v + region[0].start))
        combined = _blob(points)
        contained = [p for p in projected
                     if np.all(p >= combined.bounds[:2] - 2) and np.all(p <= combined.bounds[2:] + 2)]
        if len(contained) == 2 and np.linalg.norm(contained[0] - contained[1]) >= 6:
            assignment = ((points[:, None] - contained) ** 2).sum(axis=2).argmin(axis=1)
            split = [points[assignment == i] for i in range(2)]
            if min(map(len, split)) >= min_pixels:
                blobs.extend(_blob(part) for part in split)
                continue
        blobs.append(combined)
    return sorted(blobs, key=lambda blob: blob.count, reverse=True)[:4]


def _triangulate(blobs, cameras):
    camera_a, camera_b = cameras
    ray_a, ray_b = [camera.ray(blob.center) for camera, blob in zip(cameras, blobs)]
    cosine = float(ray_a @ ray_b)
    delta = camera_b.origin - camera_a.origin
    denominator = 1 - cosine * cosine
    if denominator < 1e-4:
        return None
    distance_a = (ray_a @ delta - cosine * (ray_b @ delta)) / denominator
    distance_b = (cosine * (ray_a @ delta) - ray_b @ delta) / denominator
    if min(distance_a, distance_b) <= 0:
        return None
    point_a = camera_a.origin + distance_a * ray_a
    point_b = camera_b.origin + distance_b * ray_b
    return (point_a + point_b) / 2


def _stereo_pair(blobs, cameras, color):
    center = _triangulate(blobs, cameras)
    if center is None or np.any((center < _WORKSPACE_MIN) | (center > _WORKSPACE_MAX)):
        return None
    expected = []
    observed = []
    for camera, blob in zip(cameras, blobs):
        pixels = camera.project(center + _CORNERS)
        predicted = np.concatenate((pixels.min(axis=1), pixels.max(axis=1)), axis=1)
        expected.append(predicted)
        observed.append(blob.bounds)
    residual = np.stack(expected, axis=1) - np.stack(observed)
    error_by_size = np.sqrt(np.square(residual).mean(axis=(1, 2)))
    size_index = int(error_by_size.argmin())
    error = float(error_by_size[size_index])
    resolution_scale = (2 * cameras[0].half + 1) / 128
    error /= resolution_scale
    if error > 4.5:
        return None
    confidence = float(np.exp(-.5 * (error / 2.6) ** 2))
    counts = tuple(blob.count for blob in blobs)
    pose = BoxPose(color, tuple(map(float, center)), tuple(map(float, _SIZES[size_index])),
                   confidence, counts)
    return error, pose


def _single_view(blobs, unmatched, previous, poses, camera_index, camera, color):
    scale = (2 * camera.half + 1) / 128
    remaining = [
        pose for pose in previous
        if pose.color == color and not any(
            np.linalg.norm(np.asarray(pose.center) - current.center) < .065 for current in poses
        )
    ]
    candidates = []
    for blob_index in unmatched:
        blob = blobs[blob_index]
        for prior_index, prior in enumerate(remaining):
            prior_center = np.asarray(prior.center)
            u, v, depth = camera.coordinates(prior_center)
            if depth <= 0:
                continue
            prior_pixel = camera.half + camera.focal * np.array([u, -v]) / depth
            shift = float(np.linalg.norm(blob.center - prior_pixel)) / scale
            if shift > 12:
                continue
            direction = camera.ray(blob.center)
            center = camera.origin + direction * depth / (direction @ camera.axes[2])
            if np.any((center < _WORKSPACE_MIN) | (center > _WORKSPACE_MAX)):
                continue
            counts = (blob.count, 0) if camera_index == 0 else (0, blob.count)
            confidence = min(.45, prior.confidence * .9) * (1 - shift / 24)
            candidates.append((shift, blob_index, prior_index,
                               BoxPose(color, tuple(map(float, center)), prior.size, confidence, counts)))
    used_blobs, used_priors = set(), set()
    matches = []
    for _, blob_index, prior_index, pose in sorted(candidates, key=lambda match: match[0]):
        if blob_index not in used_blobs and prior_index not in used_priors:
            matches.append(pose)
            used_blobs.add(blob_index)
            used_priors.add(prior_index)
    return matches


def locate_boxes(frame: np.ndarray, previous: tuple[BoxPose, ...] | list[BoxPose] = ()) -> list[BoxPose]:
    """Return visible boxes in a tiled front|side uint8 RGB frame.

    More than one pose can have the same color. Pass the last estimates to split
    touching same-color masks and carry a briefly occluded box through a single
    view. A single-view result has one zero pixel count and confidence at most
    0.45. A box hidden in both views is omitted.
    """
    if (frame.ndim != 3 or frame.shape != (frame.shape[0], 2 * frame.shape[0], 3)
            or frame.shape[0] < 32 or frame.dtype != np.uint8):
        raise ValueError("expected a tiled front|side uint8 RGB frame of shape (H, 2*H, 3)")
    resolution = frame.shape[0]
    cameras = _calibration(resolution)
    masks = (_masks(frame[:, :resolution]), _masks(frame[:, resolution:]))
    min_pixels = max(5, round(12 * (resolution / 128) ** 2))
    estimates = []
    for color in masks[0]:
        expected = np.asarray([pose.center for pose in previous if pose.color == color]).reshape(-1, 3)
        components = [
            _components(camera_masks[color], camera.project(expected), min_pixels)
            for camera_masks, camera in zip(masks, cameras)
        ]
        front, side = components
        poses = []
        matched = [set(), set()]
        if front and side:
            pairs = [[_stereo_pair((a, b), cameras, color) for b in side] for a in front]
            costs = np.full((len(front), len(side) + len(front)), 4.6)
            for i, row in enumerate(pairs):
                for j, pair in enumerate(row):
                    if pair is not None:
                        costs[i, j] = pair[0]
            rows, cols = linear_sum_assignment(costs)
            for i, j in zip(rows, cols):
                if j < len(side) and pairs[i][j] is not None:
                    poses.append(pairs[i][j][1])
                    matched[0].add(i)
                    matched[1].add(j)
        for index, (blobs, camera) in enumerate(zip(components, cameras)):
            if previous:
                unmatched = [i for i in range(len(blobs)) if i not in matched[index]]
                poses.extend(_single_view(blobs, unmatched, previous, poses, index, camera, color))
        estimates.extend(poses)
    return estimates
