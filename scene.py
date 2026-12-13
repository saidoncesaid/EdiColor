"""Causal scene cut detection from a luminance guide."""
from collections import deque

import cv2
import numpy as np


DETECTORS = ("legacy", "structure")


def luminance_guide(features, size, scale=2):
    width, height = size
    small = features[0, 0, :height, :width]
    if scale != 1:
        small = cv2.resize(small, ((width + scale - 1) // scale, (height + scale - 1) // scale),
                           interpolation=cv2.INTER_AREA)
    return cv2.convertScaleAbs(small, alpha=255)


def legacy_cut(guide, previous, mean_difference):
    if mean_difference > 46:
        return True
    if mean_difference <= 26:
        return False
    hist = cv2.calcHist([guide], [0], None, [32], [0, 256]) / guide.size
    previous_hist = cv2.calcHist([previous], [0], None, [32], [0, 256]) / previous.size
    distance = 0.5 * cv2.norm(hist, previous_hist, cv2.NORM_L1)
    return distance > 0.34


def structure_loss(guide, previous, *, allow_inversion=False):
    """Patch matching that tolerates local shifts and exposure changes."""
    size = (128, 72)
    current = cv2.resize(guide, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    before = cv2.resize(previous, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    radius = 8
    padded = cv2.copyMakeBorder(before, radius, radius, radius, radius, cv2.BORDER_REPLICATE)
    losses = []
    for y in range(0, size[1], 24):
        for x in range(0, size[0], 32):
            patch = current[y:y + 24, x:x + 32]
            old_patch = before[y:y + 24, x:x + 32]
            patch_sd = cv2.meanStdDev(patch)[1].item()
            old_sd = cv2.meanStdDev(old_patch)[1].item()
            if max(patch_sd, old_sd) < 4:
                continue
            search = padded[y:y + 24 + 2 * radius, x:x + 32 + 2 * radius]
            minimum, correlation, _, _ = cv2.minMaxLoc(
                cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
            )
            if allow_inversion:
                correlation = max(correlation, -minimum)
            if patch_sd < 3:
                correlation = 0
            losses.append(1 - correlation)
    return float(np.median(losses)) if losses else 0.0


class StructuralCutDetector:
    """Compare local structure and luminance changes over the last five frame pairs."""

    def __init__(self):
        self.differences = deque(maxlen=5)

    def reset(self):
        self.differences.clear()

    def update(self, guide, previous, mean_difference):
        recent = self.differences
        baseline = sum(recent) / len(recent) if recent else 0
        peak = max(recent, default=0)
        recent.append(mean_difference)
        if mean_difference < max(12, 1.6 * baseline + 2, 0.95 * peak):
            return False
        # Negative correlation can preserve structure, as in a lightning effect.
        loss = structure_loss(guide, previous, allow_inversion=True)
        if loss >= 0.70:
            return True
        if mean_difference < 22:
            return False
        return loss >= 0.58 or (loss >= 0.40 and mean_difference >= 2 * baseline + 2)
