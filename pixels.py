"""Optional locally compiled pixel loops. See README for build instructions."""
import ctypes as ct
from pathlib import Path

import cv2
import numpy as np


def _load():
    try:
        lib = ct.CDLL(str(Path(__file__).with_name("_pixels.so")))
    except OSError:
        return None
    f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    u = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    lib.render.argtypes = [ct.c_int, ct.c_int, u, f, f, u]
    lib.correct.argtypes = [ct.c_int, ct.c_int] + [f] * 8
    lib.neutral.argtypes = [ct.c_int, ct.c_int, f, f, ct.c_float, ct.c_float]
    lib.render.restype = lib.correct.restype = lib.neutral.restype = None
    return lib


lib = _load()


def supported(light, ab):
    return (lib is not None and light.size < 2**29 and light.ndim == 2
            and ab.ndim == 3 and ab.shape[-1] == 2 and ab.dtype == np.float32)


def render(light, ab):
    a, b = cv2.split(ab)
    if a.shape != light.shape:
        a = cv2.resize(a, light.shape[::-1])
        b = cv2.resize(b, light.shape[::-1])
    result = np.empty((*light.shape, 3), np.uint8)
    lib.render(light.size, cv2.getNumThreads(), np.ascontiguousarray(light), a, b, result)
    return result


def correct(light, base, anchor, slope, contrast, lower, upper):
    result = np.empty((*light.shape, 2), np.float32)
    arrays = (light, base, anchor, slope, contrast, lower, upper)
    if any(a.shape != result.shape for a in (base, slope, lower, upper)) or any(
            a.shape != light.shape for a in (anchor, contrast)):
        raise ValueError("Inconsistent chroma refinement grids")
    lib.correct(light.size, cv2.getNumThreads(), *map(np.ascontiguousarray, arrays), result)
    return result
