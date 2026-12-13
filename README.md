# EdiColor

**Efficient Deep Image Colorization** · *Less than a million parameters. A world of color.*

EdiColor-RT, the real-time model of the EdiColor family, adds color to black-and-white photos and films on CPU or NVIDIA CUDA. The 4.04 MB ONNX model uses **991,109 learned parameters** from a 994,955-parameter checkpoint. It predicts chroma on smaller grids and combines the result with the full-resolution lightness of the input.

![Visitors on a rocky coast in Acadia National Park, shown in grayscale, with EdiColor-RT color, and in the original colors](assets/acadia-coast.jpg)

## What's new in v2

The v2 model uses scene and regional color palettes at decode temperature 0.50. Luminance-guided sharpening brings out chroma edges, while selective neutralization and white balance reduce warm casts in light, low-chroma areas. Photos and video keep their aspect ratio through inference. The scripts use ONNX Runtime, NumPy and OpenCV.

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

### Enable the optimized pixel conversion

For the measured speeds, build the optional C++17 library once on the target machine. The following Linux command works with GCC for both CPU and CUDA inference.

```sh
g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp-simd -fPIC -shared -pthread pixels.cpp -o _pixels.so
```

Keep the compiled library local to that machine. Without it, the scripts use NumPy and OpenCV for the same processing steps. Floating-point rounding can differ. The ONNX graph has no dependency on this library.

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

The video defaults are `--method gated --cut-detector structure`. The filter blends past color into regions with stable luminance and resets at detected cuts. Use `--method motion` to align past chroma with optical flow, or `--method raw` for independent frame predictions. Video output is a constant-frame-rate MP4 at the input's average rate, with audio encoded as AAC by default. Use `--audio-codec copy` for MP4-compatible input audio. `--size` controls the model's internal short edge and defaults to 256 for photos and 192 for video.

```sh
sha256sum -c model/SHA256SUMS
```

## Examples

Each comparison shows **grayscale | EdiColor-RT | original**. The example panels come from the original v2 export. The optimized release can produce slightly different colors.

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

The comparison uses 200 validation photos (Flickr, ImageNet and Places365, equally weighted) at 512 × 512, converted to grayscale for input. Both releases use a 256-pixel internal short edge. The optimized model reduced ΔE on 119 photos compared with the previous release. The CPU results below use the compiled pixel library.

| Metric | Previous release | Initial v2 | Optimized v2 |
| --- | ---: | ---: | ---: |
| ΔE ↓ | 15.156 | 14.497 | 14.477 |
| Mean chroma | 14.905 | 13.277 | 13.300 |
| Correct vivid color ↑ | 32.795% | 32.813% | 32.723% |
| Spots ↓ | 4.208% | 3.877% | 3.861% |

- **ΔE** is mean per-pixel Euclidean error in CIE a*/b*, computed from the rendered RGB output. **Mean chroma** is mean C* in that output. Reference chroma is 15.991.
- **Correct vivid color** is the share of pixels with reference C* > 40 predicted with C* > 30 and within 30° of the reference hue.
- **Spots** are the share of pixels with reference C* < 10 predicted with C* > 30.

The optimized graph retains 160 of 238 color centers, selected by mean predicted probability on the 14 grayscale example panels. It uses the original scene and regional palettes. Sharpening and white balance run at half the internal width and height. Rare saturated colors can change, and outputs are no longer pixel-identical to the initial v2 reference.

We also tested the first 50 photos with 16:9 and 9:16 center crops. With the optimized model, preserving aspect ratio gave ΔE 13.677 and 1.776% spots. Resizing the same crops to a square gave ΔE 13.711 and 1.873% spots.

### Video

Video restores the processed chroma to the resized input grid before temporal filtering. The comparison used the Acadia wildlife and Spring demos and an 8-second Acadia B-roll excerpt, with a 192-pixel internal short edge. In the filter-first test, both model outputs shared motion and gating on the half-resolution grid. Flicker is mean motion-aligned change in a*/b* error after removing reference color changes. P95 is the 95th percentile of the 290 valid frame-pair means. Edge error is the mean absolute difference in chroma gradient magnitude from the original frames.

| Method | Stage order | Flicker mean / P95 ↓ | Edge error ↓ |
| --- | --- | ---: | ---: |
| `raw` | Independent frames | 2.688 / 8.278 | 0.912 |
| `gated` | Filter first | 1.979 / 5.436 | 0.914 |
| `gated` | Post-process first | 1.984 / 5.342 | 0.912 |
| `motion` | Filter first | 1.856 / 4.892 | 0.917 |
| `motion` | Post-process first | 1.768 / 4.611 | 0.914 |

### Speed

| Workload | Previous release | Optimized v2 |
| --- | ---: | ---: |
| CPU photo, size 256 | 16.12 ms | 14.75 ms |
| CPU 1080p video, size 192 | 19.79 fps | 35.42 fps |
| CPU 1080p video, size 256 | 17.87 fps | 28.71 fps |
| CUDA 1080p video, size 192 | 19.49 fps | 31.84 fps |
| CUDA 1080p video, size 256 | 19.79 fps | 32.32 fps |

Measured on an Intel Core i5-12500H and GeForce RTX 3050 Ti Laptop GPU (4 GB) on battery power with four ONNX Runtime/OpenCV threads. Optimized v2 uses the optional compiled library, an ordered video pipeline and six x264 threads. The previous release uses two x264 threads. Both use the veryfast preset at CRF 18. Photo latency is the median of 100 alternating in-memory runs per release on 512 × 512 inputs. Video is the median of three `gated` runs per configuration on 192 Acadia wildlife frames at 1920 × 1080 and 24 fps. Video time includes FFmpeg decoding, H.264 encoding and AAC audio. Session setup is timed separately.

## ONNX interface

The packaged graph uses opset 17 and decode temperature 0.50. It includes the learned palette and color centers.

| Tensor | Type and shape | Contents |
| --- | --- | --- |
| `features` | float32 `[N, 4, H, W]` | Channel 0 is CIE L* / 100 in [0, 1]. Channels 1–3 are reserved and ignored. Set them to zero. |
| `ab` | float32 `[N, 2, ceil(H/2), ceil(W/2)]` | Refined CIE a* and b*, divided by 128. |
| `ab_coarse` | float32 `[N, 2, ceil(H/4), ceil(W/4)]` | Coarse CIE a* and b*, divided by 128, used for directional sharpening. |

Batch and spatial dimensions are dynamic. The scripts use batches of one and resize with the aspect ratio preserved. The graph pads the bottom and right to multiples of 32 and crops both outputs to their input extents. The scripts refine the half-resolution chroma, restore it to the resized grid for temporal filtering and combine it with the original full-resolution lightness. CUDA inference uses FP32 precision with TF32 disabled.

## Limitations

Color is inferred from visual context and can differ from the original. Whites can still take on a cast and underwater footage can stay muted. Wide frames require more memory at the same internal short edge. The video evaluation used modern footage. Speed on phones has yet to be measured.

## Training data and attribution

EdiColor-RT was trained by distillation with chroma labels from DDColor Large, an Apache-2.0 teacher. The training sources include [COCO](https://cocodataset.org/), [Places365](http://places2.csail.mit.edu/), [Open Images](https://storage.googleapis.com/openimages/web/index.html), color films cataloged as public domain by the [Internet Archive](https://archive.org/), and [Blender open films](https://studio.blender.org/films/). Datasets and individual works have their own terms of use.

Kang et al., *DDColor: Towards Photo-Realistic Image Colorization via Dual Decoders*, ICCV 2023. [Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Kang_DDColor_Towards_Photo-Realistic_Image_Colorization_via_Dual_Decoders_ICCV_2023_paper.html) · [DDColor project](https://github.com/piddnad/DDColor)

The inference code and EdiColor-RT weights are available under the [Apache License 2.0](LICENSE). Example media carry the terms listed in the [media credits](docs/CREDITS.md).
