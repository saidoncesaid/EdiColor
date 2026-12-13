"""Directional chroma sharpening, white balance, and warm-tone correction."""

import math
import pixels

import cv2
import numpy as np


CONTRAST_WINDOW = np.ones((3, 3), np.uint8)
CHROMA_WINDOW = np.ones((5, 5), np.uint8)


def upsample_grid(values, shape, factor):
    height, width = shape
    return cv2.resize(values, None, fx=factor, fy=factor,
                      interpolation=cv2.INTER_LINEAR)[:height, :width]


def box_filter(values):
    return cv2.boxFilter(values, -1, (3, 3), borderType=cv2.BORDER_REFLECT101)


def magnitude(ab):
    return cv2.magnitude(*cv2.split(ab))


def directional_weight(guide, coarse):
    lx = cv2.Sobel(guide, -1, 1, 0, ksize=1, scale=0.5)
    ly = cv2.Sobel(guide, -1, 0, 1, ksize=1, scale=0.5)
    ax, bx = cv2.split(cv2.Sobel(coarse, -1, 1, 0, ksize=1, scale=0.5))
    ay, by = cv2.split(cv2.Sobel(coarse, -1, 0, 1, ksize=1, scale=0.5))
    an, bn = ax * lx + ay * ly, bx * lx + by * ly
    light_energy = lx * lx + ly * ly
    chroma_energy = ax * ax + ay * ay + bx * bx + by * by
    alignment = np.minimum(
        (an * an + bn * bn) / ((light_energy + 0.05) * (chroma_energy + 0.25)), 1.0
    )
    return 0.15 + (1.4 - 0.15) * alignment


def sharpen(light, base, coarse):
    height, width = light.shape
    # Replicate only the partial 2×2 cells at the right and bottom edges.
    guide_input = cv2.copyMakeBorder(light, 0, (-height) % 2, 0, (-width) % 2,
                                     cv2.BORDER_REPLICATE)
    guide = cv2.resize(guide_input, coarse.shape[:2][::-1], interpolation=cv2.INTER_AREA)
    power = directional_weight(guide, coarse)
    average = box_filter(guide)
    variance = np.maximum(box_filter(guide * guide) - average * average, 0.0)
    covariance = box_filter(guide[..., None] * coarse) - average[..., None] * box_filter(coarse)
    slope = box_filter(covariance / (variance[..., None] + 0.65 ** 2))
    anchor = upsample_grid(average, light.shape, 2)
    slope = upsample_grid(slope * power[..., None], light.shape, 2)
    contrast = cv2.morphologyEx(light, cv2.MORPH_GRADIENT, CONTRAST_WINDOW)
    if pixels.supported(light, base):
        return pixels.correct(light, base, anchor, slope, contrast,
                              cv2.erode(base, CHROMA_WINDOW), cv2.dilate(base, CHROMA_WINDOW))
    detail = (light - anchor) * np.clip((contrast - 4.0) / 4.0, 0.0, 1.0)
    delta = slope * detail[..., None]
    gain = np.minimum(1.0, 8.0 / np.maximum(magnitude(delta), 1e-6))
    corrected = base + delta * gain[..., None]
    lower, upper = cv2.erode(base, CHROMA_WINDOW), cv2.dilate(base, CHROMA_WINDOW)
    corrected = cv2.min(cv2.max(corrected, lower), upper)

    initial, current = magnitude(base), magnitude(corrected)
    energy = initial * initial
    guard = 0.7 * np.clip((energy - 20.0 ** 2) / (26.0 ** 2 - 20.0 ** 2), 0.0, 1.0)
    guard *= np.clip((45.0 ** 2 - energy) / (45.0 ** 2 - 35.0 ** 2), 0.0, 1.0)
    excess = np.maximum(current - initial, 0.0)
    corrected *= (1.0 - guard * excess / np.maximum(current, 1e-6))[..., None]
    return corrected


def white_offset(light, ab):
    a, b = ab[::2, ::2, 0], ab[::2, ::2, 1]
    neutral = (light[::2, ::2] > 75.0) & (a * a + b * b < 12.0 ** 2)
    if np.count_nonzero(neutral) < max(32, math.ceil(neutral.size * 0.02)):
        return 0.0, 0.0
    da = float(np.median(a[neutral])) * 0.5
    db = float(np.median(b[neutral])) * 0.5
    limit = min(1.0, 5.0 / max(math.hypot(da, db), 1e-6))
    return da * limit, db * limit


def neutralize(light, ab):
    da, db = white_offset(light, ab)
    a, b = cv2.split(ab)
    chroma = cv2.magnitude(a, b)
    weight = np.clip((30.0 - chroma) / 18.0, 0.0, 1.0)
    result_a = a - da * weight
    result_b = b - db * weight
    # Warm hues have full weight from 30° to 100°, with 5° shoulders.
    lo = np.clip((b - 0.466308 * a) / (np.maximum(a, 0.0) * 0.111043 + 1e-6), 0.0, 1.0)
    hi = np.clip((a + 0.267949 * b) / (np.maximum(b, 0.0) * 0.091622 + 1e-6), 0.0, 1.0)
    weight = np.clip((20.0 - chroma) / 6.0, 0.0, 1.0)
    bright = 0.78 + 0.22 * np.clip((light - 75.0) / 15.0, 0.0, 1.0)
    gain = 0.5 * lo * hi * weight * bright
    result_a -= gain * a
    result_b -= gain * b
    return cv2.merge((result_a, result_b))


def refine(light, fine, coarse):
    # Match the model's stride-two grid, including partial cells at odd edges.
    height, width = light.shape
    if height % 2 or width % 2:
        light = cv2.copyMakeBorder(light, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)
    light = cv2.resize(light, fine.shape[:2][::-1], interpolation=cv2.INTER_AREA)
    ab = sharpen(light, fine, coarse)
    if pixels.supported(light, ab):
        pixels.lib.neutral(light.size, cv2.getNumThreads(), np.ascontiguousarray(light),
                           ab, *white_offset(light, ab))
    else:
        ab = neutralize(light, ab)
    return upsample_grid(ab, (height, width), 2)
