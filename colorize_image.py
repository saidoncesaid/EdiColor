"""Colorize a black-and-white image with EdiColor-RT."""

import argparse
import os
from pathlib import Path
from tempfile import mkstemp

import cv2

from inference import MODEL, Colorizer, load_predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="output image, for example a PNG")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--size", type=int, default=256, help="short edge of the model input")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    if source == output or not output.suffix:
        parser.error("Output must be a different file with an image extension.")
    if not source.is_file():
        parser.error("Input must be an existing image file.")
    if min(args.size, args.threads) < 1:
        parser.error("Size and thread count must be positive.")

    bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if bgr is None:
        parser.error(f"Could not read the image: {source}")
    colorizer = Colorizer(load_predictor(args.model, args.device, args.threads), args.size)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    result = cv2.cvtColor(colorizer(rgb), cv2.COLOR_RGB2BGR)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = mkstemp(prefix=".colorize-", suffix=output.suffix, dir=output.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        if not cv2.imwrite(str(temporary), result):
            raise RuntimeError(f"Could not write the image: {output}")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{output} | {rgb.shape[1]}×{rgb.shape[0]}")


if __name__ == "__main__":
    main()
