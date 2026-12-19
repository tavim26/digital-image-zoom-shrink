# Digital Image Zoom & Shrink

Laboratory project for the **Image Processing** course

Manual C++ implementations of classic image resizing algorithms, built on OpenCV
and compared against `cv::resize`.

## Features

| Operation | Methods |
|-----------|---------|
| Zoom (scale > 1)     | Nearest Neighbor, Bilinear, Bicubic (Catmull-Rom) |
| Shrink (0 < scale < 1) | Direct subsampling, Gaussian filtering + subsampling |

- Grayscale and color images (1, 3 or 4 channels)
- Multithreaded, separable implementation
- Side-by-side comparison of methods
- Benchmark tool with OpenCV as reference

## Project structure

```
include/resize/   public headers (zoom, shrink, method registry)
src/              algorithm implementations
app/main.cpp      interactive / command-line viewer
app/benchmark.cpp performance measurements
docs/             project documentation (Romanian)
```

## Requirements

- C++17 compiler (GCC or Clang)
- CMake 3.16+
- OpenCV 4

On Ubuntu / Linux Mint:

```bash
sudo apt install build-essential cmake libopencv-dev
```

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Usage

**Interactive menu**

```bash
./build/image-zoom-shrink path/to/image.jpg
```

**Single method or comparison**

```bash
./build/image-zoom-shrink IMAGE -m METHOD -s SCALE [--gray]
```

| `METHOD` | Description |
|----------|-------------|
| `nearest`, `bilinear`, `bicubic` | one zoom method |
| `subsample`, `gaussian`          | one shrink method |
| `zoom`, `shrink`                 | compare all methods of that type |

Examples:

```bash
./build/image-zoom-shrink photo.jpg -m zoom -s 3
./build/image-zoom-shrink photo.jpg -m shrink -s 0.25 --gray
```

Press any key in an image window to close the results.

## Benchmark

```bash
./build/izs-benchmark                       # synthetic 1920x1080 color image
./build/izs-benchmark photo.jpg -n 30 -z 3 -s 0.3
./build/izs-benchmark --gray -t 1           # single thread
```

Reports mean, median and minimum time (ms) for each method, next to `cv::resize`.

## Results at a glance

- **Nearest Neighbor**: fastest, but produces blocky edges.
- **Bilinear**: smooth, slightly blurry.
- **Bicubic**: sharpest result, highest cost.
- **Subsampling**: fast, but causes aliasing on fine details.
- **Gaussian + subsampling**: removes aliasing at the cost of a light blur.

See [`docs/documentation.pdf`](docs/documentation.pdf) for the theory and full analysis.
