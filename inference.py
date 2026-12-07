"""ONNX Runtime inference and shared Lab conversion."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

AB_SCALE = 128.0
MODEL = Path(__file__).resolve().parent / "model" / "edicolor-rt.onnx"


class OnnxPredictor:
    def __init__(self, path, device, threads):
        provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"{provider} is unavailable. Install onnxruntime-gpu for CUDA.")
        if device == "cuda":
            ort.preload_dlls()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=[provider])
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"ONNX Runtime could not initialize {provider}.")
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, inputs):
        return self.session.run(None, {self.input_name: inputs})[0]


def load_predictor(path, device, threads):
    cv2.setNumThreads(threads)
    return OnnxPredictor(path, device, threads)


class Colorizer:
    def __init__(self, predictor, internal_size):
        if internal_size < 1:
            raise ValueError("The internal size must be positive.")
        self.predictor = predictor
        self.internal_size = internal_size
        ramp = np.arange(256, dtype=np.uint8)[None, :]
        neutral_rgb = cv2.cvtColor(ramp, cv2.COLOR_GRAY2RGB)
        self.gray_to_lightness = cv2.extractChannel(cv2.cvtColor(neutral_rgb, cv2.COLOR_RGB2LAB), 0)

    def prepare(self, frame):
        # In OpenCV's 8-bit Lab encoding, L = 255 * L*/100 and neutral ab = 128.
        if frame.ndim == 2:
            lightness = cv2.LUT(frame, self.gray_to_lightness)
        else:
            lightness = cv2.extractChannel(cv2.cvtColor(frame, cv2.COLOR_RGB2LAB), 0)
        height, width = lightness.shape
        scale = self.internal_size / min(height, width)
        small_width, small_height = round(width * scale), round(height * scale)
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        small_l = cv2.resize(
            lightness, (small_width, small_height), interpolation=interpolation
        ).astype(np.float32)
        small_l *= 1.0 / 255.0
        padded_height = (small_height + 31) // 32 * 32
        padded_width = (small_width + 31) // 32 * 32
        features = np.zeros((1, 4, padded_height, padded_width), dtype=np.float32)
        features[0, 0] = np.pad(
            small_l, ((0, padded_height - small_height), (0, padded_width - small_width)),
            mode="edge",
        )
        return features, lightness, (small_width, small_height)

    @staticmethod
    def render(prediction, lightness, small_size):
        width, height = small_size
        ab = prediction[0].transpose(1, 2, 0)
        # Restore the model output to input scale before removing padding.
        ab = cv2.resize(ab, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)[:height, :width]
        full_height, full_width = lightness.shape
        # Resize in 8-bit Lab to avoid a full-resolution floating-point buffer.
        ab = cv2.convertScaleAbs(ab, alpha=AB_SCALE, beta=128)
        ab = cv2.resize(ab, (full_width, full_height), interpolation=cv2.INTER_LINEAR)
        lab = np.empty((full_height, full_width, 3), dtype=np.uint8)
        cv2.mixChannels([lightness, ab], [lab], [0, 0, 1, 1, 2, 2])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    def __call__(self, frame):
        features, lightness, small_size = self.prepare(frame)
        return self.render(self.predictor(features), lightness, small_size)
