# EdiColor

**Efficient Deep Image Colorization** · *Less than a million parameters. A world of color.*

EdiColor-RT, the real-time model of the EdiColor family, adds color to black-and-white photos and films on CPU or NVIDIA CUDA. The 4.04 MB ONNX model has **999,952 parameters**, about 55× fewer than DDColor Tiny and 228× fewer than DDColor Large. It predicts only chroma on a smaller grid and combines it with the full-resolution lightness of the input. On an RTX 3050 Ti Laptop 4 GB, the video pipeline processed 1080p footage faster than the 24 fps source rate, including decoding and H.264 encoding.

![Visitors on a rocky coast in Acadia National Park, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/acadia-coast.jpg)

## Quick start

Use Python 3.12, the version used for verification. For video, put `ffmpeg` and `ffprobe` on your PATH and use a build with the `libx264` encoder. Run these commands from the repository root.

Choose one installation below.

### CPU installation

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

### CUDA installation

In a fresh virtual environment, install the GPU build of ONNX Runtime in place of the CPU build. This command installs the CUDA 12 and cuDNN 9 runtime libraries on supported systems. An NVIDIA driver compatible with CUDA 12 is required.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install 'onnxruntime-gpu[cuda,cudnn]==1.23.2' 'numpy>=1.26,<3' 'opencv-python>=4.12,<5'
```

### Colorize a photo and a clip

The two FFmpeg commands extract the grayscale panels from the bundled examples. For your own media, substitute your input paths in the two Python commands.

```sh
mkdir -p output
ffmpeg -loglevel error -y -i assets/acadia-wildlife.jpg -vf 'crop=iw/3:ih-24:0:24,format=gray' -frames:v 1 -update 1 output/gray.png
ffmpeg -loglevel error -y -i assets/acadia-wildlife.mp4 -vf 'crop=iw/3:ih-24:0:24' -an -c:v libx264 -pix_fmt yuv420p output/gray.mp4
python colorize_image.py output/gray.png output/color.png
python colorize_video.py output/gray.mp4 output/color.mp4
```

For CUDA, run the same inputs with `--device cuda`.

```sh
python colorize_image.py output/gray.png output/color-cuda.png --device cuda
python colorize_video.py output/gray.mp4 output/color-cuda.mp4 --device cuda
```

The video defaults are `--method gated --cut-detector structure` for both PC and phone deployments. The filter blends past color into regions with stable luminance and resets at detected cuts. Use `--method raw` for independent frame predictions. Video output is a constant-frame-rate MP4 at the input's average rate, with audio encoded as AAC by default. Use `--audio-codec copy` for MP4-compatible input audio. `--size` controls the model's internal short edge and defaults to 256 for photos and 192 for video.

```sh
sha256sum -c model/SHA256SUMS
```

## Examples

Each comparison shows **grayscale | EdiColor-RT | original**. The examples were selected for close color and natural-looking results; the benchmark tables below use the full evaluation sets.

### Live action

![A bird against a blue sky, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/acadia-wildlife.jpg)

![A dog walker in a Tokyo park, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/tokyo-dog-walker.jpg)

![Hikers on a hillside, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/acadia-hikers.jpg)

![A deer in a birch forest, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/acadia-deer.jpg)

![Pink granite under a blue sky, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/acadia-granite.jpg)

![A tree-lined road with parked cars, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/acadia-road.jpg)

![A mountain view with clouds, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/acadia-mountain-view.jpg)

![Rice fields seen from the air, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/thailand-rice-fields.jpg)

![A coral reef in turquoise water, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/coral-reef.jpg)

### Animation

The animated films below were sampled sparsely (about one frame per second) during training.

![A girl holding a glowing creature, from Spring, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/spring-girl.jpg)

![A flying squirrel, from Big Buck Bunny, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/big-buck-bunny.jpg)

![A red-haired character in a meadow, from Cosmos Laundromat, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/cosmos-laundromat.jpg)

![A cliff above the sea, from Caminandes: Llamigos, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/caminandes-cliff.jpg)

### Video

[Acadia wildlife clip](assets/acadia-wildlife.mp4) · [Spring animation clip](assets/spring.mp4) · [Media credits and licenses](docs/CREDITS.md)

## Results

### Photos

EdiColor-RT uses the epoch 20 checkpoint. Its aggregate is an unweighted mean over the four complete validation sets. The DDColor columns use the supplied full-set scores.

| Metric | EdiColor-RT | DDColor Tiny | DDColor Large |
| --- | ---: | ---: | ---: |
| ΔE ↓ | 20.47 | 19.48 | 18.56 |
| Correct coverage ↑ | 42.94% | 52.7% | 57.3% |
| Spots ↓ | 8.20% | 7.2% | 6.5% |
| Orange spots ↓ | 2.48% | 2.4% | 1.8% |
| Green → red ↓ | 11.12% | 10.0% | 8.4% |
| Green → green ↑ | 59.23% | 59.6% | 60.9% |
| False red ↓ | 15.87% | 12.7% | 12.0% |

| EdiColor-RT validation set | ΔE ↓ | Correct coverage ↑ | Spots ↓ | Orange spots ↓ | Green → red ↓ | Green → green ↑ | False red ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 14.55 | 43.20% | 5.02% | 2.16% | 9.14% | 54.49% | 13.24% |
| New | 17.54 | 46.59% | 7.88% | 3.16% | 9.74% | 56.69% | 16.80% |
| Rare colors | 27.35 | 40.48% | 12.69% | 2.74% | 12.80% | 67.82% | 17.44% |
| High color contrast | 22.46 | 41.50% | 7.22% | 1.85% | 12.80% | 57.90% | 16.00% |

The photo evaluation uses 256 × 256 crops and holds reference lightness fixed. In the definitions below, C* is Lab chroma and hue is measured in degrees around the Lab a*/b* plane.

- **ΔE** is mean per-pixel CIE76 color error. With lightness fixed, this is the Euclidean distance in a*/b*.
- **Correct coverage** is the share of reference pixels with C* > 40 predicted with C* > 30 and within 30° of the reference hue.
- **Spots** are reference pixels with C* < 10 predicted with C* > 30, as a share of that low-chroma group. **Orange spots** use the same denominator and require predicted hue in [30°, 75°).
- **Green → red** and **green → green** are rates among reference green pixels with hue in [95°, 200°) and C* > 12. Predictions count as green with hue in the same interval and C* > 8, or as red with hue in [330°, 360°) or [0°, 75°) and C* > 15.
- **False red** is the rate of those red predictions among pixels whose reference hue is outside the red ranges or whose reference C* is below 12.

### Video

The quality evaluation used a 192-pixel internal short edge and the structural cut detector. The animation scores below cover the eight held-out HERO and Coffee Run clips. The live-action scores cover 20 held-out clips comprising 5,759 frames.

| Evaluation set | Method | ΔE76 ↓ | Flicker mean / P95 ↓ |
| --- | --- | ---: | ---: |
| Animation | `raw` | 24.54 | 4.36 / 11.74 |
| Animation | `gated` | 24.22 | 2.49 / 6.37 |
| Live action | `raw` | 18.96 | 2.33 / 5.47 |
| Live action | `gated` | 18.89 | 1.55 / 3.50 |

Video ΔE76 compares the rendered frame with the original colors before encoding. Flicker measures the remaining frame-to-frame chroma error after aligning motion and subtracting the reference's own color change. The evaluator excludes marked cuts and frame pairs with less than 10% valid alignment. P95 is the 95th percentile of frame-pair averages.

| End-to-end CUDA throughput | `raw` | `gated` |
| --- | ---: | ---: |
| Coffee Run, 1920 × 804 at 24 fps, original timing run with legacy cut detection | 42.64 fps | 41.31 fps |
| Acadia B-roll, 1920 × 1080 at 24 fps, release check with structural cut detection | 25.50 fps | 26.13 fps |

Throughput is the median of three runs on an RTX 3050 Ti Laptop 4 GB and Intel Core i5-12500H, with a 192-pixel internal short edge and four ONNX Runtime/OpenCV threads. Times include decoding and H.264 encoding, with session setup measured separately. The Coffee Run run copied audio. The 1080p release check used the 7–15 second interval of the credited Acadia wildlife source with synthetic audio encoded as AAC.

## ONNX interface

The packaged graph uses opset 17 and decode temperature 0.55.

| Tensor | Type and shape | Contents |
| --- | --- | --- |
| `features` | float32 `[N, 4, H, W]` | Channel 0 is CIE L* / 100 in [0, 1]. Channels 1–3 are zero for automatic colorization. |
| `ab` | float32 `[N, 2, ceil(H/2), ceil(W/2)]` | Predicted CIE a* and b*, divided by 128, in that order. |

Batch and spatial dimensions are dynamic. The scripts use batches of one, resize with the aspect ratio preserved, and pad the bottom and right to multiples of 32. They bilinearly upsample chroma, remove padding, and combine it with the input lightness at the original resolution. Video filtering runs on the smaller chroma grid before rendering.

## Limitations

Whites can take on a yellow cast. Underwater footage can stay muted or nearly grayscale. Where several colors are plausible, the model tends toward muted colors. Color is inferred from visual context, so it can differ from the original. The video evaluation used modern footage. Speed on phones has yet to be measured.

## Training data and attribution

EdiColor-RT was trained by distillation with chroma labels from DDColor Large, an Apache-2.0 teacher. The training sources include [COCO](https://cocodataset.org/), [Places365](http://places2.csail.mit.edu/), [Open Images](https://storage.googleapis.com/openimages/web/index.html), color films cataloged as public domain by the [Internet Archive](https://archive.org/), and [Blender open films](https://studio.blender.org/films/). Datasets and individual works have their own terms of use.

Kang et al., *DDColor: Towards Photo-Realistic Image Colorization via Dual Decoders*, ICCV 2023. [Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Kang_DDColor_Towards_Photo-Realistic_Image_Colorization_via_Dual_Decoders_ICCV_2023_paper.html) · [DDColor project](https://github.com/piddnad/DDColor)

The inference code and EdiColor-RT weights are available under the [Apache License 2.0](LICENSE). Example media carry the terms listed in the [media credits](docs/CREDITS.md).
