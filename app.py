import streamlit as st
import numpy as np
from PIL import Image
import io
import cv2
from scipy import ndimage

st.set_page_config(
    page_title="Image Processing Lab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}
.stApp {
    background: #0d0f14;
    color: #e8eaf0;
}
section[data-testid="stSidebar"] {
    background: #13151c;
    border-right: 1px solid #2a2d3a;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stRadio label,
section[data-testid="stSidebar"] label {
    color: #a0a4b8 !important;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
h1 {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2.2rem;
    background: linear-gradient(135deg, #60a5fa, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.02em;
}
h2, h3 {
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    color: #c7cbe0;
}
.task-badge {
    display: inline-block;
    background: linear-gradient(135deg, #1e2235, #252840);
    border: 1px solid #3a3f5c;
    border-radius: 8px;
    padding: 4px 12px;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: #7c85b8;
    letter-spacing: 0.08em;
    margin-bottom: 16px;
}
.result-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: #6b7199;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    text-align: center;
    margin-top: 6px;
}
.upload-hint {
    background: #13151c;
    border: 1px dashed #2e3250;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    color: #4a506e;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
}
div[data-testid="stImage"] img {
    border-radius: 8px;
    border: 1px solid #2a2d3a;
}
.stSlider > div > div > div {
    background: #252840 !important;
}
.stButton > button {
    background: linear-gradient(135deg, #3b4fd8, #6b3fd8);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.06em;
    padding: 10px 20px;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #4d64f5, #8457f5);
    transform: translateY(-1px);
    box-shadow: 0 8px 24px rgba(91, 71, 220, 0.4);
}
div[data-testid="stExpander"] {
    background: #13151c;
    border: 1px solid #2a2d3a;
    border-radius: 10px;
}
.sidebar-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #4a506e;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    padding: 8px 0 4px 0;
    border-bottom: 1px solid #1e2235;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────
def pil_to_cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

def cv_to_pil(arr: np.ndarray) -> Image.Image:
    if arr.ndim == 2:
        return Image.fromarray(arr.astype(np.uint8))
    return Image.fromarray(cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_BGR2RGB))

def to_gray_cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(pil_to_cv(img), cv2.COLOR_BGR2GRAY)

def show_pair(col1, col2, orig: Image.Image, result, label_orig="INPUT", label_result="RESULT"):
    with col1:
        st.image(orig, use_container_width=True)
        st.markdown(f'<p class="result-label">{label_orig}</p>', unsafe_allow_html=True)
    with col2:
        if isinstance(result, np.ndarray):
            result = cv_to_pil(result)
        st.image(result, use_container_width=True)
        st.markdown(f'<p class="result-label">{label_result}</p>', unsafe_allow_html=True)

def clip(arr):
    return np.clip(arr, 0, 255).astype(np.uint8)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 IP Lab")
    st.markdown('<div class="sidebar-title">Upload Image</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("", type=["png", "jpg", "jpeg", "bmp", "tiff"])

    st.markdown('<div class="sidebar-title">Category</div>', unsafe_allow_html=True)
    category = st.selectbox("", [
        "1. Point Operations",
        "2. Color Image Operations",
        "3. Image Histogram",
        "4. Neighborhood Processing",
        "5. Image Restoration",
        "6. Image Segmentation",
        "7. Edge Detection",
        "8. Mathematical Morphology",
    ], label_visibility="collapsed")

    st.markdown('<div class="sidebar-title">Task</div>', unsafe_allow_html=True)

    TASKS = {
        "1. Point Operations": [
            "Addition", "Subtraction", "Division", "Complement"
        ],
        "2. Color Image Operations": [
            "Change Red Channel", "Swap R→G", "Eliminate Red"
        ],
        "3. Image Histogram": [
            "Histogram Stretching", "Histogram Equalization"
        ],
        "4. Neighborhood Processing": [
            "Average Filter", "Laplacian Filter",
            "Maximum Filter", "Minimum Filter",
            "Median Filter", "Mode Filter"
        ],
        "5. Image Restoration": [
            "Salt & Pepper → Average", "Salt & Pepper → Median",
            "Salt & Pepper → Outlier", "Gaussian → Averaging",
            "Gaussian → Average Filter"
        ],
        "6. Image Segmentation": [
            "Basic Global Thresholding", "Automatic (Otsu) Thresholding",
            "Adaptive Thresholding"
        ],
        "7. Edge Detection": [
            "Sobel Detector"
        ],
        "8. Mathematical Morphology": [
            "Image Dilation", "Image Erosion", "Image Opening",
            "Internal Boundary", "External Boundary", "Morphological Gradient"
        ],
    }

    task = st.selectbox("", TASKS[category], label_visibility="collapsed")

    st.markdown("---")
    st.markdown('<p style="font-family:\'Space Mono\',monospace;font-size:0.65rem;color:#3a3f5c;text-align:center;">Image Processing Lab · v1.0</p>', unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("# Image Processing Lab")
st.markdown(f'<span class="task-badge">▸ {category.split(". ")[1]}  /  {task}</span>', unsafe_allow_html=True)

if uploaded is None:
    st.markdown('<div class="upload-hint">⬅ Upload an image from the sidebar to begin</div>', unsafe_allow_html=True)
    st.stop()

img_pil = Image.open(uploaded).convert("RGB")
img_cv  = pil_to_cv(img_pil)
img_gray = to_gray_cv(img_pil)

col1, col2 = st.columns(2, gap="large")

# ─────────────────────────────────────────────────────────────────────────────
# 1. POINT OPERATIONS
# ─────────────────────────────────────────────────────────────────────────────
if category == "1. Point Operations":

    if task == "Complement":
        # Complement needs only one image
        result = 255 - img_gray
        show_pair(col1, col2, img_pil, result, label_result="255 − IMAGE 1")

    else:
        # Addition, Subtraction, Division → need a second image
        st.markdown('<div class="sidebar-title" style="margin-bottom:10px;">Upload Second Image</div>', unsafe_allow_html=True)
        uploaded2 = st.file_uploader("Second image", type=["png", "jpg", "jpeg", "bmp", "tiff"], key="img2")

        if uploaded2 is None:
            st.markdown('<div class="upload-hint">⬆ Upload a second image to perform this operation</div>', unsafe_allow_html=True)
            st.stop()

        img_pil2 = Image.open(uploaded2).convert("RGB")

        # Resize second image to match first
        if img_pil2.size != img_pil.size:
            img_pil2 = img_pil2.resize(img_pil.size, Image.LANCZOS)
            st.caption("⚠️ Second image was resized to match the first image dimensions.")

        img_gray2 = to_gray_cv(img_pil2)

        # Show the two input images side by side
        with col1:
            st.image(img_pil, use_container_width=True)
            st.markdown('<p class="result-label">IMAGE 1</p>', unsafe_allow_html=True)
        with col2:
            st.image(img_pil2, use_container_width=True)
            st.markdown('<p class="result-label">IMAGE 2</p>', unsafe_allow_html=True)

        st.markdown("---")
        col_r1, col_r2 = st.columns([1, 1], gap="large")

        if task == "Addition":
            result = clip(img_gray.astype(np.int32) + img_gray2.astype(np.int32))
            with col_r1:
                st.markdown('<p class="result-label">IMAGE 1 + IMAGE 2</p>', unsafe_allow_html=True)
                st.image(result, use_container_width=True)

        elif task == "Subtraction":
            result = clip(img_gray.astype(np.int32) - img_gray2.astype(np.int32))
            with col_r1:
                st.markdown('<p class="result-label">IMAGE 1 − IMAGE 2</p>', unsafe_allow_html=True)
                st.image(result, use_container_width=True)

        elif task == "Division":
            # Avoid division by zero
            denom = img_gray2.astype(np.float32)
            denom[denom == 0] = 1
            raw = (img_gray.astype(np.float32) / denom) * 128
            result = clip(raw)
            with col_r1:
                st.markdown('<p class="result-label">IMAGE 1 ÷ IMAGE 2</p>', unsafe_allow_html=True)
                st.image(result, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# 2. COLOR IMAGE OPERATIONS
# ─────────────────────────────────────────────────────────────────────────────
elif category == "2. Color Image Operations":
    arr = np.array(img_pil).copy()

    if task == "Change Red Channel":
        val = st.slider("Red channel value", 0, 255, 200)
        arr[:, :, 0] = val
        show_pair(col1, col2, img_pil, Image.fromarray(arr), label_result=f"RED={val}")

    elif task == "Swap R→G":
        arr[:, :, 0], arr[:, :, 1] = np.array(img_pil)[:, :, 1].copy(), np.array(img_pil)[:, :, 0].copy()
        show_pair(col1, col2, img_pil, Image.fromarray(arr), label_result="R↔G SWAPPED")

    elif task == "Eliminate Red":
        arr[:, :, 0] = 0
        show_pair(col1, col2, img_pil, Image.fromarray(arr), label_result="RED=0")

# ─────────────────────────────────────────────────────────────────────────────
# 3. HISTOGRAM
# ─────────────────────────────────────────────────────────────────────────────
elif category == "3. Image Histogram":
    if task == "Histogram Stretching":
        mn, mx = img_gray.min(), img_gray.max()
        if mx > mn:
            stretched = ((img_gray.astype(np.float32) - mn) / (mx - mn) * 255).astype(np.uint8)
        else:
            stretched = img_gray.copy()
        show_pair(col1, col2, img_pil, stretched, label_result="STRETCHED")
        st.caption(f"Original range: [{mn}, {mx}]  →  Stretched to [0, 255]")

    elif task == "Histogram Equalization":
        equalized = cv2.equalizeHist(img_gray)
        show_pair(col1, col2, img_pil, equalized, label_result="EQUALIZED")

# ─────────────────────────────────────────────────────────────────────────────
# 4. NEIGHBORHOOD PROCESSING
# ─────────────────────────────────────────────────────────────────────────────
elif category == "4. Neighborhood Processing":
    ksize = st.slider("Kernel size", 3, 15, 3, step=2)

    if task == "Average Filter":
        result = cv2.blur(img_gray, (ksize, ksize))
        show_pair(col1, col2, img_pil, result, label_result=f"AVG {ksize}×{ksize}")

    elif task == "Laplacian Filter":
        lap = cv2.Laplacian(img_gray, cv2.CV_64F)
        result = clip(np.abs(lap))
        show_pair(col1, col2, img_pil, result, label_result="LAPLACIAN")

    elif task == "Maximum Filter":
        result = ndimage.maximum_filter(img_gray, size=ksize)
        show_pair(col1, col2, img_pil, result, label_result=f"MAX {ksize}×{ksize}")

    elif task == "Minimum Filter":
        result = ndimage.minimum_filter(img_gray, size=ksize)
        show_pair(col1, col2, img_pil, result, label_result=f"MIN {ksize}×{ksize}")

    elif task == "Median Filter":
        result = cv2.medianBlur(img_gray, ksize if ksize % 2 == 1 else ksize + 1)
        show_pair(col1, col2, img_pil, result, label_result=f"MEDIAN {ksize}×{ksize}")

    elif task == "Mode Filter":
        from scipy.stats import mode as scipy_mode
        half = ksize // 2
        padded = np.pad(img_gray, half, mode='edge')
        result = np.zeros_like(img_gray)
        for i in range(img_gray.shape[0]):
            for j in range(img_gray.shape[1]):
                patch = padded[i:i+ksize, j:j+ksize].flatten()
                result[i, j] = scipy_mode(patch, keepdims=True).mode[0]
        show_pair(col1, col2, img_pil, result, label_result=f"MODE {ksize}×{ksize}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. IMAGE RESTORATION
# ─────────────────────────────────────────────────────────────────────────────
elif category == "5. Image Restoration":
    noise_amount = st.slider("Noise amount", 0.01, 0.3, 0.05)
    ksize = st.slider("Filter kernel size", 3, 15, 3, step=2)

    def add_salt_pepper(gray, amount):
        noisy = gray.copy().astype(np.float64)
        n = int(amount * gray.size)
        coords = [np.random.randint(0, i, n) for i in gray.shape]
        noisy[coords[0][:n//2], coords[1][:n//2]] = 255
        noisy[coords[0][n//2:], coords[1][n//2:]] = 0
        return noisy.astype(np.uint8)

    def add_gaussian(gray, sigma=25):
        noise = np.random.normal(0, sigma, gray.shape)
        return clip(gray.astype(np.float32) + noise)

    if task == "Salt & Pepper → Average":
        noisy = add_salt_pepper(img_gray, noise_amount)
        restored = cv2.blur(noisy, (ksize, ksize))
        col_n, col_r = st.columns(2, gap="large")
        show_pair(col_n, col_r, Image.fromarray(noisy), restored, label_orig="NOISY", label_result="AVG FILTERED")

    elif task == "Salt & Pepper → Median":
        noisy = add_salt_pepper(img_gray, noise_amount)
        restored = cv2.medianBlur(noisy, ksize if ksize % 2 == 1 else ksize + 1)
        col_n, col_r = st.columns(2, gap="large")
        show_pair(col_n, col_r, Image.fromarray(noisy), restored, label_orig="NOISY", label_result="MEDIAN FILTERED")

    elif task == "Salt & Pepper → Outlier":
        noisy = add_salt_pepper(img_gray, noise_amount)
        threshold = st.slider("Outlier threshold", 10, 100, 50)
        avg = cv2.blur(noisy.astype(np.float32), (ksize, ksize))
        diff = np.abs(noisy.astype(np.float32) - avg)
        restored = np.where(diff > threshold, avg, noisy).astype(np.uint8)
        col_n, col_r = st.columns(2, gap="large")
        show_pair(col_n, col_r, Image.fromarray(noisy), restored, label_orig="NOISY", label_result="OUTLIER REMOVED")

    elif task == "Gaussian → Averaging":
        sigma = st.slider("Gaussian sigma", 5, 80, 25)
        noisy = add_gaussian(img_gray, sigma)
        count = st.slider("Frames to average", 2, 20, 5)
        frames = np.stack([add_gaussian(img_gray, sigma) for _ in range(count)], axis=0)
        restored = frames.mean(axis=0).astype(np.uint8)
        col_n, col_r = st.columns(2, gap="large")
        show_pair(col_n, col_r, Image.fromarray(noisy), restored, label_orig="NOISY", label_result=f"AVG of {count} frames")

    elif task == "Gaussian → Average Filter":
        sigma = st.slider("Gaussian sigma", 5, 80, 25)
        noisy = add_gaussian(img_gray, sigma)
        restored = cv2.blur(noisy, (ksize, ksize))
        col_n, col_r = st.columns(2, gap="large")
        show_pair(col_n, col_r, Image.fromarray(noisy), restored, label_orig="NOISY", label_result="AVG FILTERED")

# ─────────────────────────────────────────────────────────────────────────────
# 6. IMAGE SEGMENTATION
# ─────────────────────────────────────────────────────────────────────────────
elif category == "6. Image Segmentation":
    if task == "Basic Global Thresholding":
        T = st.slider("Threshold T", 0, 255, 127)
        _, result = cv2.threshold(img_gray, T, 255, cv2.THRESH_BINARY)
        show_pair(col1, col2, img_pil, result, label_result=f"T={T}")

    elif task == "Automatic (Otsu) Thresholding":
        T, result = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        show_pair(col1, col2, img_pil, result, label_result=f"OTSU T={int(T)}")
        st.caption(f"Otsu's optimal threshold: **{int(T)}**")

    elif task == "Adaptive Thresholding":
        block = st.slider("Block size", 3, 51, 11, step=2)
        C = st.slider("C constant", -20, 20, 2)
        result = cv2.adaptiveThreshold(img_gray, 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, C)
        show_pair(col1, col2, img_pil, result, label_result=f"ADAPTIVE block={block} C={C}")

# ─────────────────────────────────────────────────────────────────────────────
# 7. EDGE DETECTION
# ─────────────────────────────────────────────────────────────────────────────
elif category == "7. Edge Detection":
    if task == "Sobel Detector":
        ksize = st.select_slider("Kernel size", options=[1, 3, 5, 7], value=3)
        sx = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=ksize)
        sy = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=ksize)
        magnitude = np.sqrt(sx**2 + sy**2)
        result = clip(magnitude / magnitude.max() * 255)

        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            st.image(img_pil, use_container_width=True)
            st.markdown('<p class="result-label">INPUT</p>', unsafe_allow_html=True)
        with c2:
            st.image(clip(np.abs(sx) / np.abs(sx).max() * 255), use_container_width=True)
            st.markdown('<p class="result-label">SOBEL-X</p>', unsafe_allow_html=True)
        with c3:
            st.image(result, use_container_width=True)
            st.markdown('<p class="result-label">MAGNITUDE</p>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# 8. MATHEMATICAL MORPHOLOGY
# ─────────────────────────────────────────────────────────────────────────────
elif category == "8. Mathematical Morphology":
    ksize = st.slider("Structuring element size", 3, 15, 5, step=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    _, binary = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if task == "Image Dilation":
        result = cv2.dilate(binary, kernel)
        show_pair(col1, col2, img_pil, result, label_result="DILATED")

    elif task == "Image Erosion":
        result = cv2.erode(binary, kernel)
        show_pair(col1, col2, img_pil, result, label_result="ERODED")

    elif task == "Image Opening":
        result = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        show_pair(col1, col2, img_pil, result, label_result="OPENED (erode→dilate)")

    elif task == "Internal Boundary":
        eroded = cv2.erode(binary, kernel)
        result = cv2.subtract(binary, eroded)
        show_pair(col1, col2, img_pil, result, label_result="INTERNAL BOUNDARY")

    elif task == "External Boundary":
        dilated = cv2.dilate(binary, kernel)
        result = cv2.subtract(dilated, binary)
        show_pair(col1, col2, img_pil, result, label_result="EXTERNAL BOUNDARY")

    elif task == "Morphological Gradient":
        dilated = cv2.dilate(binary, kernel)
        eroded  = cv2.erode(binary, kernel)
        result  = cv2.subtract(dilated, eroded)
        show_pair(col1, col2, img_pil, result, label_result="MORPH GRADIENT")
