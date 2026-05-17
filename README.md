# 🔬 Image Processing Lab

A fully-featured Streamlit app covering all required image processing tasks.

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tasks Covered

| # | Category | Tasks |
|---|----------|-------|
| 1 | **Point Operations** | Addition, Subtraction, Division, Complement |
| 2 | **Color Image Operations** | Change Red, Swap R↔G, Eliminate Red |
| 3 | **Image Histogram** | Histogram Stretching, Histogram Equalization |
| 4 | **Neighborhood Processing** | Average, Laplacian, Maximum, Minimum, Median, Mode filters |
| 5 | **Image Restoration** | Salt & Pepper → (Average / Median / Outlier), Gaussian → (Averaging / Average Filter) |
| 6 | **Image Segmentation** | Basic Global, Otsu's Automatic, Adaptive Thresholding |
| 7 | **Edge Detection** | Sobel Detector (Sx, Sy, Magnitude) |
| 8 | **Mathematical Morphology** | Dilation, Erosion, Opening, Internal Boundary, External Boundary, Morphological Gradient |

## Features
- Upload any image (PNG, JPG, BMP, TIFF)
- Every task displays **input and result side-by-side** in a subplot layout
- Interactive sliders for all tunable parameters
- Dark-themed professional UI
