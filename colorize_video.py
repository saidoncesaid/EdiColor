"""Colorize a black-and-white video with EdiColor-RT."""
import argparse
import os
from pathlib import Path
from tempfile import mkstemp
from time import perf_counter

import cv2
import numpy as np

from video_io import colorize_video
from inference import MODEL, Colorizer, load_predictor
from scene import DETECTORS, StructuralCutDetector, legacy_cut, luminance_guide


METHODS = ("raw", "ema", "gated", "motion")


class TemporalFilter:
    """Filter chroma on the model grid using the current and past frames."""

    def __init__(self, method, detector="structure"):
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        if detector not in DETECTORS:
            raise ValueError(f"Unknown cut detector: {detector}")
        self.method = method
        self.previous_ab = None
        self.previous_l = None
        self.structure = StructuralCutDetector() if detector == "structure" else None
        self.cut = False
        self.legacy_reset = False
        if method == "motion":
            self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)

    def update(self, prediction, features, size, scale=2):
        self.cut = False
        self.legacy_reset = False
        if self.method == "raw":
            return prediction
        if self.method == "ema":
            result = prediction
            if self.previous_ab is not None and self.previous_ab.shape == prediction.shape:
                result = cv2.addWeighted(prediction[0], 0.30, self.previous_ab[0], 0.70, 0)[None]
            self.previous_ab = result
            return result

        guide = luminance_guide(features, size, scale)
        height, width = guide.shape
        current = prediction[0, :, :height, :width].transpose(1, 2, 0)
        if self.previous_l is None or self.previous_l.shape != guide.shape:
            if self.structure is not None:
                self.structure.reset()
            if self.method == "motion":
                y, x = np.indices(guide.shape, dtype=np.float32)
                self.grid = np.dstack((x, y))
            result = current
        else:
            difference = cv2.absdiff(guide, self.previous_l)
            mean_difference = cv2.mean(difference)[0]
            if self.structure is None:
                self.legacy_reset = legacy_cut(guide, self.previous_l, mean_difference)
            self.cut = (self.legacy_reset if self.structure is None
                        else self.structure.update(guide, self.previous_l, mean_difference))
            result = current if self.cut else self.blend(current, guide, difference)

        self.previous_ab, self.previous_l = result, guide
        # Keep the original grid shape when the caller passes padded chroma.
        if result is not current:
            output = prediction.copy()
            output[0, :, :height, :width] = result.transpose(2, 0, 1)
            return output
        return prediction

    def blend(self, current, guide, difference):
        previous = self.previous_ab
        if self.method == "motion" and min(guide.shape) >= 24:
            flow = self.flow.calc(guide, self.previous_l, None)
            coordinates = self.grid + flow
            warped_l = cv2.remap(self.previous_l, coordinates, None, cv2.INTER_LINEAR)
            previous = cv2.remap(previous, coordinates, None, cv2.INTER_LINEAR)
            difference = cv2.absdiff(guide, warped_l)
            height, width = guide.shape
            valid = ((coordinates[..., 0] >= 0) & (coordinates[..., 0] <= width - 1)
                     & (coordinates[..., 1] >= 0) & (coordinates[..., 1] <= height - 1))
        else:
            valid = 1.0

        # Reduce the influence of past chroma where luminance changes.
        residual = cv2.blur(difference, (3, 3)).astype(np.float32)
        weight = np.clip(1 - residual / 18, 0, 1) * (0.70 * valid)
        return current + weight[..., None] * (previous - current)


class VideoColorizer(Colorizer):
    def __init__(self, predictor, internal_size, method, detector="structure"):
        super().__init__(predictor, internal_size)
        self.temporal = TemporalFilter(method, detector)

    def predict(self, prepared):
        features, lightness, size = prepared
        return self.predictor(features), features, lightness, size

    def filter_frame(self, predicted):
        prediction, features, lightness, size = predicted
        if self.has_coarse:
            ab = self.postprocess(prediction, features)
            filtered = self.temporal.update(ab.transpose(2, 0, 1)[None], features, size, scale=1)
            return filtered[0].transpose(1, 2, 0), lightness
        return self.temporal.update(prediction, features, size), lightness, size

    def finish(self, filtered):
        return self.render_lab(*filtered) if self.has_coarse else self.render(*filtered)

    def __call__(self, frame):
        return self.finish(self.filter_frame(self.predict(self.prepare(frame))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="output MP4")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--method", choices=METHODS, default="gated")
    parser.add_argument("--cut-detector", choices=DETECTORS, default="structure")
    parser.add_argument("--size", type=int, default=192, help="short edge of the model input")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--audio-codec", default="aac")
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    if source == output or output.suffix.lower() != ".mp4":
        parser.error("Output must be a different file with an .mp4 extension.")
    if source.suffix.lower() == ".part" or not source.is_file():
        parser.error("Input must be a complete video file.")
    if min(args.size, args.threads) < 1:
        parser.error("Size and thread count must be positive.")
    started = perf_counter()
    colorizer = VideoColorizer(
        load_predictor(args.model, args.device, args.threads), args.size, args.method, args.cut_detector
    )
    initialized = perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = mkstemp(prefix=".colorize-", suffix=".mp4", dir=output.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        frames, details = colorize_video(source, temporary, colorizer, args.audio_codec)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    elapsed = perf_counter() - initialized
    print(f"{output} | {details} | {frames / elapsed:.2f} fps "
          f"({elapsed:.2f} s, model setup {initialized - started:.2f} s)")


if __name__ == "__main__":
    main()
