"""Universal Visual Cover & Thumbnail Outlier Engine (all platforms & web articles).

Works across YouTube 16:9, TikTok / Reels / Shorts 9:16, Instagram Feed 4:5, Website Articles
(OpenGraph og:image / Google Discover / X / LinkedIn 1.91:1), Square 1:1 (podcasts, carousels,
e-commerce), Pinterest 2:3, and AUTO_UNIVERSAL mixed-aspect batches.

All heavy ML / imaging dependencies (PIL, cv2, torch, rapidocr, transformers) are imported
lazily inside functions so pure-NumPy/SciPy helpers load cleanly in minimal CPU environments.
"""

from __future__ import annotations

import base64
import inspect
import io
import math
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, sobel
from scipy.optimize import minimize

from .colab_runtime import unload_gpu_model
from .cognitive import _unicode_tokenize

# --- 1. Universal 2026 Surface Registry (Normalized [x0, y0, x1, y1] Masks) ---

THUMBNAIL_SURFACES_2026: Dict[str, Dict[str, Any]] = {
    "AUTO_UNIVERSAL": {
        "label": "Auto-Universal (All Aspects)",
        "short_label": "Auto",
        "target_aspect": None,
        "accepted_aspects": [],
        "min_width": 800,
        "mobile_squint_w": 168,
        "hard_masks": [],
        "caution_masks": [
            {"id": "edge_top", "norm": [0.0, 0.0, 1.0, 0.04], "label": "Outer 4% Top Margin"},
            {"id": "edge_bot", "norm": [0.0, 0.96, 1.0, 1.0], "label": "Outer 4% Bottom Margin"},
            {"id": "edge_left", "norm": [0.0, 0.0, 0.04, 1.0], "label": "Outer 4% Left Margin"},
            {"id": "edge_right", "norm": [0.96, 0.0, 1.0, 1.0], "label": "Outer 4% Right Margin"},
        ],
        "secondary_crop_norm": None,  # Dynamic: centered 3:4 portrait / 1:1 landscape-square
        "secondary_crop_label": "Dynamic Cross-Platform Safe Crop (3:4 portrait / 1:1 landscape)",
        "vlm_context": "a universal social media or web article visual cover scanned in ~200ms on mobile & desktop feeds",
    },
    "YOUTUBE_16X9": {
        "label": "YouTube Video (16:9)",
        "short_label": "YT 16:9",
        "target_aspect": 16.0 / 9.0,
        "accepted_aspects": [16.0 / 9.0],
        "min_width": 1280,
        "mobile_squint_w": 168,
        "hard_masks": [
            {"id": "duration_pill", "norm": [0.78, 0.78, 0.99, 0.97], "label": "Duration Timestamp Pill"},
            {"id": "progress_bar", "norm": [0.0, 0.96, 1.0, 1.0], "label": "Red Watched Progress Bar"},
        ],
        "caution_masks": [
            {"id": "hover_actions", "norm": [0.84, 0.03, 0.99, 0.24], "label": "Watch Later / Queue Icons"},
            {"id": "top_left_badge", "norm": [0.01, 0.03, 0.14, 0.15], "label": "NEW / Live Corner Badge"},
        ],
        "secondary_crop_norm": [0.06, 0.07, 0.94, 0.93],
        "secondary_crop_label": "Central 88% Safe Frame",
        "vlm_context": "a YouTube 16:9 video thumbnail competing on Watch Time Share (not empty clickbait) alongside the video title",
    },
    "SHORTS_REELS_TIKTOK_9X16": {
        "label": "Shorts / Reels / TikTok (9:16)",
        "short_label": "9:16 Cover",
        "target_aspect": 9.0 / 16.0,
        "accepted_aspects": [9.0 / 16.0],
        "min_width": 720,
        "mobile_squint_w": 124,
        "hard_masks": [
            {"id": "grid_top_crop", "norm": [0.0, 0.0, 1.0, 0.125], "label": "3:4 Grid Top Slice"},
            {"id": "grid_bot_crop", "norm": [0.0, 0.875, 1.0, 1.0], "label": "3:4 Grid Bottom Slice"},
            {"id": "tt_views_badge", "norm": [0.02, 0.80, 0.30, 0.875], "label": "TikTok View Count Badge"},
        ],
        "caution_masks": [
            {"id": "shorts_top", "norm": [0.0, 0.125, 1.0, 0.16], "label": "Shorts Shelf Top Crop"},
            {"id": "shorts_bot", "norm": [0.0, 0.78, 1.0, 0.875], "label": "Shorts Title / Bottom Overlay"},
        ],
        "secondary_crop_norm": [0.10, 0.125, 0.90, 0.875],
        "secondary_crop_label": "IG / TikTok 3:4 Profile Grid Safe Core",
        "vlm_context": "a vertical 9:16 TikTok / Instagram Reels / YouTube Shorts cover viewed both full-screen and cropped 3:4 in profile grids",
    },
    "INSTAGRAM_FEED_4X5": {
        "label": "Instagram Feed (4:5)",
        "short_label": "IG 4:5",
        "target_aspect": 0.8,
        "accepted_aspects": [0.8],
        "min_width": 1080,
        "mobile_squint_w": 130,
        "hard_masks": [
            {"id": "grid_top", "norm": [0.0, 0.0, 1.0, 0.035], "label": "3:4 Grid Top Trim"},
            {"id": "grid_bot", "norm": [0.0, 0.965, 1.0, 1.0], "label": "3:4 Grid Bottom Trim"},
        ],
        "caution_masks": [
            {"id": "carousel_pill", "norm": [0.82, 0.03, 0.97, 0.11], "label": "Carousel Counter Pill"},
            {"id": "tag_badge", "norm": [0.03, 0.88, 0.15, 0.96], "label": "User / Product Tag Icon"},
        ],
        "secondary_crop_norm": [0.03, 0.035, 0.97, 0.965],
        "secondary_crop_label": "IG 3:4 Grid Crop",
        "vlm_context": "an Instagram 4:5 feed post or carousel cover competing for thumb-stop and saves in a mobile grid",
    },
    "WEB_ARTICLE_OG_DISCOVER": {
        "label": "Web Article / OG / Discover (1.91:1)",
        "short_label": "Web OG",
        "target_aspect": 1.91,
        "accepted_aspects": [1.91, 16.0 / 9.0],
        "min_width": 1200,
        "mobile_squint_w": 160,
        "hard_masks": [
            {"id": "domain_pill", "norm": [0.02, 0.86, 0.34, 0.98], "label": "Domain / Site Overlay Pill"},
        ],
        "caution_masks": [
            {"id": "edge_trim_l", "norm": [0.0, 0.0, 0.05, 1.0], "label": "Left Social Card Trim"},
            {"id": "edge_trim_r", "norm": [0.95, 0.0, 1.0, 1.0], "label": "Right Social Card Trim"},
        ],
        "secondary_crop_norm": None,  # Dynamic centered 1:1 compact card crop
        "secondary_crop_label": "Google Discover / Mobile Compact 1:1 Card Crop",
        "vlm_context": "a website article OpenGraph / Google Discover / X / LinkedIn preview card paired with an editorial headline",
    },
    "SQUARE_1X1": {
        "label": "Square Cover (1:1)",
        "short_label": "1:1",
        "target_aspect": 1.0,
        "accepted_aspects": [1.0],
        "min_width": 1000,
        "mobile_squint_w": 150,
        "hard_masks": [],
        "caution_masks": [
            {"id": "corner_btn", "norm": [0.76, 0.76, 0.97, 0.97], "label": "Corner Play / Cart Badge"},
        ],
        "secondary_crop_norm": [0.07, 0.07, 0.93, 0.93],
        "secondary_crop_label": "Rounded-Card Safe Core",
        "vlm_context": "a 1:1 square cover (podcast episode, LinkedIn/IG carousel, playlist, or e-commerce card)",
    },
    "PINTEREST_2X3": {
        "label": "Pinterest Pin (2:3)",
        "short_label": "Pin 2:3",
        "target_aspect": 2.0 / 3.0,
        "accepted_aspects": [2.0 / 3.0],
        "min_width": 1000,
        "mobile_squint_w": 170,
        "hard_masks": [
            {"id": "pin_save", "norm": [0.70, 0.02, 0.97, 0.12], "label": "Red Save Button"},
            {"id": "pin_lens", "norm": [0.80, 0.86, 0.97, 0.97], "label": "Visual Search Lens Icon"},
        ],
        "caution_masks": [
            {"id": "pin_bottom", "norm": [0.0, 0.78, 1.0, 1.0], "label": "Expanded Pin Metadata Footer"},
        ],
        "secondary_crop_norm": [0.06, 0.08, 0.94, 0.78],
        "secondary_crop_label": "Upper-to-Middle Pin Hero Zone",
        "vlm_context": "a 2:3 Pinterest vertical pin competing in a 2-column mobile masonry discovery feed",
    },
}

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

_ASPECT_SNAP_TARGETS = [
    (1.91, "1.91:1"),
    (16.0 / 9.0, "16:9"),
    (4.0 / 3.0, "4:3"),
    (1.0, "1:1"),
    (4.0 / 5.0, "4:5"),
    (3.0 / 4.0, "3:4"),
    (2.0 / 3.0, "2:3"),
    (9.0 / 16.0, "9:16"),
]


# --- 2. Image Loading, Aspect-Ratio Classification & Surface Masks ---

def _resolve_surface_key(surface: str) -> str:
    key = str(surface or "AUTO_UNIVERSAL").strip().upper()
    return key if key in THUMBNAIL_SURFACES_2026 else "AUTO_UNIVERSAL"


def load_image_rgb(path: Path | str) -> np.ndarray:
    """Loads an image as contiguous uint8 RGB [H, W, 3] with EXIF transpose and RGBA mid-gray flatten."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")
    try:
        from PIL import Image, ImageOps

        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
                bg.alpha_composite(rgba)
                rgb = bg.convert("RGB")
            else:
                rgb = im.convert("RGB")
            return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    except ImportError:
        import cv2

        bgr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if bgr is None:
            raise RuntimeError(f"Cannot decode image: {p}")
        if bgr.ndim == 2:
            return np.stack([bgr, bgr, bgr], axis=-1).astype(np.uint8)
        if bgr.shape[2] == 4:
            alpha = bgr[:, :, 3:4].astype(np.float32) / 255.0
            rgb_fg = bgr[:, :, 2::-1].astype(np.float32)
            out = rgb_fg * alpha + 128.0 * (1.0 - alpha)
            return np.clip(np.round(out), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(bgr[:, :, ::-1].astype(np.uint8))


def _resize_rgb(rgb: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Resizes RGB uint8 array cleanly using Pillow -> cv2 -> pure NumPy fallback."""
    out_w = max(1, int(out_w))
    out_h = max(1, int(out_h))
    h, w = rgb.shape[:2]
    if h == out_h and w == out_w:
        return rgb
    try:
        from PIL import Image

        resample = Image.Resampling.LANCZOS if (out_w < w or out_h < h) else Image.Resampling.BICUBIC
        return np.asarray(Image.fromarray(rgb).resize((out_w, out_h), resample=resample), dtype=np.uint8)
    except ImportError:
        try:
            import cv2

            interp = cv2.INTER_AREA if (out_w < w or out_h < h) else cv2.INTER_LINEAR
            return cv2.resize(rgb, (out_w, out_h), interpolation=interp)
        except ImportError:
            yi = np.linspace(0, max(0, h - 1), out_h).astype(int)
            xi = np.linspace(0, max(0, w - 1), out_w).astype(int)
            return rgb[np.ix_(yi, xi)]


def _resize_gray_float(arr: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Resizes 2D float array cleanly using Pillow -> cv2 -> pure NumPy fallback."""
    out_w = max(1, int(out_w))
    out_h = max(1, int(out_h))
    h, w = arr.shape[:2]
    if h == out_h and w == out_w:
        return arr.astype(np.float32, copy=False)
    try:
        from PIL import Image

        im = Image.fromarray(np.asarray(arr, dtype=np.float32), mode="F")
        return np.asarray(im.resize((out_w, out_h), resample=Image.Resampling.BILINEAR), dtype=np.float32)
    except ImportError:
        try:
            import cv2

            interp = cv2.INTER_AREA if (out_w < w or out_h < h) else cv2.INTER_LINEAR
            return cv2.resize(np.asarray(arr, dtype=np.float32), (out_w, out_h), interpolation=interp)
        except ImportError:
            yi = np.linspace(0, max(0, h - 1), out_h).astype(int)
            xi = np.linspace(0, max(0, w - 1), out_w).astype(int)
            return np.asarray(arr[np.ix_(yi, xi)], dtype=np.float32)


def _scale_to_max_side(rgb: np.ndarray, max_side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    cur = max(h, w)
    if cur <= max_side:
        return rgb
    s = max_side / float(cur)
    return _resize_rgb(rgb, max(1, int(round(w * s))), max(1, int(round(h * s))))


def _write_png_bytes_stdlib(rgb: np.ndarray) -> bytes:
    """Pure-stdlib RGB PNG encoder fallback when neither Pillow nor cv2 is installed."""
    h, w, _ = rgb.shape
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw_rows, 6)) + _chunk(b"IEND", b"")


def encode_image_data_url(rgb: np.ndarray, max_side: int = 640, quality: int = 82) -> str:
    """Encodes an RGB uint8 image into a base64 JPEG (or PNG fallback) data URL."""
    small = _scale_to_max_side(rgb, max_side)
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(small).save(buf, format="JPEG", quality=int(quality), optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except ImportError:
        try:
            import cv2

            ok, enc = cv2.imencode(".jpg", small[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            if ok:
                return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")
        except ImportError:
            pass
    return "data:image/png;base64," + base64.b64encode(_write_png_bytes_stdlib(small)).decode("ascii")


def classify_aspect_ratio(w: int, h: int) -> Dict[str, Any]:
    """Classifies native image aspect ratio, orientation, and viewer scanpath expectation."""
    ratio = float(w) / max(1.0, float(h))
    label = f"{ratio:.2f}:1"
    for target, name in _ASPECT_SNAP_TARGETS:
        if abs(ratio - target) / target <= 0.04:
            label = name
            break
    if ratio > 1.08:
        orientation = "landscape"
        scanpath = "Left-to-right horizontal scan (visual anchor left/center -> headline below/right)"
    elif ratio < 0.92:
        orientation = "portrait"
        scanpath = "Vertical center-first scan (protect middle 3:4 core from grid top/bottom crops)"
    else:
        orientation = "square"
        scanpath = "Center-radial focal scan (1 dominant focal anchor inside rounded corners)"
    return {
        "aspect_ratio": round(ratio, 3),
        "aspect_label": label,
        "orientation": orientation,
        "scanpath_pattern": scanpath,
    }


def evaluate_surface_compliance(w: int, h: int, surface_key: str) -> Dict[str, Any]:
    """Validates native resolution and aspect ratio against target surface specs."""
    sk = _resolve_surface_key(surface_key)
    spec = THUMBNAIL_SURFACES_2026[sk]
    ratio = float(w) / max(1.0, float(h))
    warnings_out: List[str] = []

    min_w = int(spec.get("min_width") or 0)
    res_ok = w >= min_w
    if not res_ok:
        if sk == "WEB_ARTICLE_OG_DISCOVER":
            warnings_out.append(
                f"Width {w}px < 1200px: ineligible for Google Discover large image previews (max-image-preview:large)."
            )
        elif sk == "YOUTUBE_16X9":
            warnings_out.append(f"Width {w}px < 1280px: YouTube recommends 1280x720 minimum (3840x2160 for 4K TVs).")
        else:
            warnings_out.append(f"Width {w}px < recommended {min_w}px minimum for {spec['label']}.")

    accepted = list(spec.get("accepted_aspects") or [])
    if not accepted and spec.get("target_aspect") is not None:
        accepted = [float(spec["target_aspect"])]

    if not accepted:
        aspect_ok = True
    else:
        aspect_ok = any(abs(ratio - float(t)) / float(t) <= 0.12 for t in accepted)
        if not aspect_ok:
            lbl = classify_aspect_ratio(w, h)["aspect_label"]
            expected_txt = " or ".join(classify_aspect_ratio(int(round(t * 100)), 100)["aspect_label"] for t in accepted)
            warnings_out.append(
                f"Aspect ratio mismatch: uploaded {lbl} ({w}x{h}) for {spec['label']} (expected {expected_txt} ±12%)."
            )

    return {
        "surface_key": sk,
        "aspect_ok": aspect_ok,
        "resolution_ok": res_ok,
        "min_width_px": min_w,
        "compliance_warnings": warnings_out,
    }


def _compute_secondary_crop_norm(h: int, w: int, surface_key: str) -> List[float]:
    sk = _resolve_surface_key(surface_key)
    spec = THUMBNAIL_SURFACES_2026[sk]
    fixed = spec.get("secondary_crop_norm")
    if fixed is not None:
        return [float(x) for x in fixed]
    ratio = float(w) / max(1.0, float(h))
    if sk == "WEB_ARTICLE_OG_DISCOVER":
        # Centered 1:1 compact Discover / mobile card crop
        if ratio > 1.0:
            half_w = (float(h) / max(1.0, float(w))) * 0.5
            return [round(max(0.0, 0.5 - half_w), 4), 0.0, round(min(1.0, 0.5 + half_w), 4), 1.0]
        half_h = (float(w) / max(1.0, float(h))) * 0.5
        return [0.0, round(max(0.0, 0.5 - half_h), 4), 1.0, round(min(1.0, 0.5 + half_h), 4)]
    # AUTO_UNIVERSAL: dynamic 3:4 for portrait, 1:1 for landscape/square
    if h > w * 1.05:
        target_r = 0.75
        if ratio < target_r:
            vis_h = (float(w) / target_r) / max(1.0, float(h))
            pad = max(0.0, (1.0 - vis_h) * 0.5)
            return [0.0, round(pad, 4), 1.0, round(1.0 - pad, 4)]
        vis_w = (float(h) * target_r) / max(1.0, float(w))
        pad = max(0.0, (1.0 - vis_w) * 0.5)
        return [round(pad, 4), 0.0, round(1.0 - pad, 4), 1.0]
    # Landscape/square -> centered 1:1 square
    if ratio > 1.0:
        vis_w = float(h) / max(1.0, float(w))
        pad = max(0.0, (1.0 - vis_w) * 0.5)
        return [round(pad, 4), 0.0, round(1.0 - pad, 4), 1.0]
    return [0.05, 0.05, 0.95, 0.95]


def resolve_surface_masks(
    h: int,
    w: int,
    surface_key: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]:
    """Rasterizes (hard_mask, caution_mask, secondary_crop_mask, secondary_crop_norm) onto (h, w)."""
    sk = _resolve_surface_key(surface_key)
    spec = THUMBNAIL_SURFACES_2026[sk]
    hard_mask = np.zeros((h, w), dtype=np.bool_)
    caution_mask = np.zeros((h, w), dtype=np.bool_)

    def _paint(mask: np.ndarray, items: Sequence[Dict[str, Any]]) -> None:
        for item in items:
            nx0, ny0, nx1, ny1 = item["norm"]
            x0 = max(0, min(w, int(round(nx0 * w))))
            x1 = max(0, min(w, int(round(nx1 * w))))
            y0 = max(0, min(h, int(round(ny0 * h))))
            y1 = max(0, min(h, int(round(ny1 * h))))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = True

    _paint(hard_mask, spec.get("hard_masks", []))
    _paint(caution_mask, spec.get("caution_masks", []))
    caution_mask = caution_mask & (~hard_mask)

    crop_norm = _compute_secondary_crop_norm(h, w, sk)
    cx0, cy0, cx1, cy1 = crop_norm
    inside_crop = np.zeros((h, w), dtype=np.bool_)
    ix0, ix1 = max(0, min(w, int(round(cx0 * w)))), max(0, min(w, int(round(cx1 * w))))
    iy0, iy1 = max(0, min(h, int(round(cy0 * h)))), max(0, min(h, int(round(cy1 * h))))
    if ix1 > ix0 and iy1 > iy0:
        inside_crop[iy0:iy1, ix0:ix1] = True
    secondary_crop_mask = ~inside_crop
    return hard_mask, caution_mask, secondary_crop_mask, crop_norm


# --- 3. Pure-NumPy/SciPy Pre-Attentive Visual Physics ---

def rgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Vectorized D65 sRGB uint8 [H, W, 3] -> CIE L*a*b* float32 (L in [0, 100])."""
    srgb = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    # sRGB to XYZ (D65)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    delta = 6.0 / 29.0
    d3 = delta ** 3
    k = 1.0 / (3.0 * delta ** 2)

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > d3, np.cbrt(np.maximum(t, 0.0)), k * t + 4.0 / 29.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return np.stack([L, a, bb], axis=-1).astype(np.float32)


def _shannon_entropy_bits(arr: np.ndarray, bins: int = 32) -> float:
    flat = np.nan_to_num(arr.ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if flat.size == 0:
        return 0.0
    lo, hi = float(np.percentile(flat, 1)), float(np.percentile(flat, 99))
    if hi - lo < 1e-6:
        return 0.0
    hist, _ = np.histogram(flat, bins=bins, range=(lo, hi))
    p = hist.astype(np.float64)
    total = float(p.sum())
    if total <= 0:
        return 0.0
    p = p[p > 0] / total
    return float(-np.sum(p * np.log2(p)))


def compute_visual_clutter_metrics(rgb_u8: np.ndarray) -> Dict[str, float]:
    """Rosenholtz-inspired Feature Congestion, Subband Entropy, Luminance Contrast & Oversaturation."""
    work = _scale_to_max_side(rgb_u8, 320)
    lab = rgb_to_lab(work)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    # Multi-scale local variance across sigma = 1, 2, 4
    fc_scales: List[float] = []
    for sig in (1.0, 2.0, 4.0):
        l_mu = gaussian_filter(L, sigma=sig)
        l_std = np.sqrt(np.maximum(0.0, gaussian_filter((L - l_mu) ** 2, sigma=sig * 1.5)))
        a_mu = gaussian_filter(a, sigma=sig)
        b_mu = gaussian_filter(b, sigma=sig)
        c_std = np.sqrt(
            np.maximum(
                0.0,
                gaussian_filter((a - a_mu) ** 2 + (b - b_mu) ** 2, sigma=sig * 1.5),
            )
        )
        gx = sobel(l_mu, axis=1)
        gy = sobel(l_mu, axis=0)
        mag = np.hypot(gx, gy)
        # Double-angle orientation dispersion weights strong gradients
        c2 = gaussian_filter(mag * np.cos(2.0 * np.arctan2(gy, gx)), sigma=sig * 1.5)
        s2 = gaussian_filter(mag * np.sin(2.0 * np.arctan2(gy, gx)), sigma=sig * 1.5)
        m_avg = gaussian_filter(mag, sigma=sig * 1.5) + 1e-6
        orient_disp = np.clip(1.0 - np.hypot(c2, s2) / m_avg, 0.0, 1.0)
        scale_score = float(np.mean(l_std / 24.0 + c_std / 36.0 + orient_disp * 0.9))
        fc_scales.append(scale_score)

    raw_fc = float(np.mean(fc_scales))
    # Calibrated smooth mapping onto 0-100: clean hero ~10-32, balanced ~32-52, noisy clutter ~68-100
    visual_clutter_score = float(np.clip(raw_fc * 48.0, 0.0, 100.0))

    # 3-level Difference-of-Gaussians subband entropy (Rosenholtz 2007 chroma weight = 0.0625)
    se_total = 0.0
    for ch, wt in ((L, 1.0), (a, 0.0625), (b, 0.0625)):
        prev = ch
        ch_ent = 0.0
        for sig in (1.0, 2.0, 4.0):
            nxt = gaussian_filter(ch, sigma=sig)
            ch_ent += _shannon_entropy_bits(prev - nxt, bins=32)
            prev = nxt
        se_total += wt * ch_ent
    subband_entropy = float(np.clip(se_total, 0.0, 20.0))

    # Luminance dynamic contrast (P95 - P05 of L*)
    lum_contrast = float(np.clip(np.percentile(L, 95) - np.percentile(L, 5), 0.0, 100.0))

    # HSV oversaturation trap (S > 0.85 and V > 0.40)
    rgb_f = work.astype(np.float32) / 255.0
    cmax = rgb_f.max(axis=-1)
    cmin = rgb_f.min(axis=-1)
    sat = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
    oversat_pct = float(np.mean((sat > 0.85) & (cmax > 0.40)) * 100.0)

    return {
        "visual_clutter_score": round(visual_clutter_score, 1),
        "subband_entropy": round(subband_entropy, 2),
        "luminance_contrast_p95_p05": round(lum_contrast, 1),
        "oversaturation_pct": round(oversat_pct, 1),
    }


def compute_dual_mode_edge_contrast(lab: np.ndarray) -> Dict[str, Any]:
    """Checks outer 4% border ring contrast against Dark (#0F0F0F, L*≈5) & Light (#FFFFFF, L*≈100) feeds."""
    L = lab[..., 0]
    h, w = L.shape
    by = max(1, int(round(h * 0.04)))
    bx = max(1, int(round(w * 0.04)))
    mask = np.zeros((h, w), dtype=np.bool_)
    mask[:by, :] = True
    mask[-by:, :] = True
    mask[:, :bx] = True
    mask[:, -bx:] = True
    ring = L[mask]
    dark_c = float(np.mean(np.abs(ring - 5.0)))
    light_c = float(np.mean(np.abs(ring - 100.0)))
    dark_bleed = dark_c < 16.0
    light_bleed = light_c < 16.0
    # Best survival requires holding readable edge boundary against BOTH dark and light UIs
    survival = float(np.clip(0.55 * min(dark_c, light_c) / 42.0 * 100.0 + 0.45 * (dark_c + light_c) / 95.0 * 100.0, 0.0, 100.0))
    return {
        "dark_mode_edge_contrast": round(dark_c, 1),
        "light_mode_edge_contrast": round(light_c, 1),
        "dark_mode_bleed": bool(dark_bleed),
        "light_mode_bleed": bool(light_bleed),
        "dual_mode_survival_score": round(survival, 1),
    }


def compute_mobile_squint_structure(rgb_u8: np.ndarray, mobile_w: int = 168) -> float:
    """Measures luminance/edge structure surviving downscale to real mobile feed width (0-100%)."""
    work = _scale_to_max_side(rgb_u8, 320)
    wh, ww = work.shape[:2]
    mw = max(24, min(ww, int(mobile_w)))
    mh = max(24, int(round(wh * (mw / max(1.0, float(ww))))))
    down = _resize_rgb(work, mw, mh)
    up = _resize_rgb(down, ww, wh)

    def _luma_grad(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        f = img.astype(np.float32)
        y = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
        g = np.hypot(sobel(y, axis=1), sobel(y, axis=0))
        return y.ravel(), g.ravel()

    y0, g0 = _luma_grad(work)
    y1, g1 = _luma_grad(up)

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        sa, sb = float(a.std()), float(b.std())
        if sa < 1e-5 or sb < 1e-5:
            return 1.0 if abs(sa - sb) < 1e-5 else 0.0
        return float(np.clip(np.corrcoef(a, b)[0, 1], 0.0, 1.0))

    score = (0.45 * _corr(y0, y1) + 0.55 * _corr(g0, g1)) * 100.0
    return round(float(np.clip(score, 0.0, 100.0)), 1)


# --- 4. Static-Image Eye-Tracking Saliency (UNISAL SALICON GPU / FFT+LAB+Haar CPU) ---

def _load_haar_cascade():
    try:
        import cv2

        path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        clf = cv2.CascadeClassifier(path)
        return clf if not clf.empty() else None
    except Exception:
        return None


def _detect_faces_gray(gray_u8: np.ndarray, face_cascade: Any) -> Tuple[int, float, np.ndarray]:
    """Returns (face_count, face_area_pct, gaussian_face_map_0_1)."""
    sh, sw = gray_u8.shape[:2]
    fmap = np.zeros((sh, sw), dtype=np.float32)
    if face_cascade is None:
        return 0, 0.0, fmap
    try:
        faces = face_cascade.detectMultiScale(gray_u8, scaleFactor=1.15, minNeighbors=4, minSize=(16, 16))
        if len(faces) == 0:
            return 0, 0.0, fmap
        yy, xx = np.mgrid[0:sh, 0:sw]
        occ = np.zeros((sh, sw), dtype=np.bool_)
        for fx, fy, fw, fh in faces:
            occ[max(0, fy) : min(sh, fy + fh), max(0, fx) : min(sw, fx + fw)] = True
            cx, cy = fx + fw * 0.5, fy + fh * 0.42
            sx, sy = max(2.0, fw * 0.45), max(2.0, fh * 0.45)
            fmap = np.maximum(fmap, np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)).astype(np.float32))
        return int(len(faces)), float(occ.mean() * 100.0), fmap
    except Exception:
        return 0, 0.0, fmap


def compute_static_saliency(
    rgb_u8: np.ndarray,
    unisal_model: Any = None,
    device: str = "cpu",
    face_cascade: Any = None,
) -> Tuple[np.ndarray, str, int, float]:
    """Computes static image eye-tracking saliency map (0..1 float32) + face count & area %."""
    h, w = rgb_u8.shape[:2]
    work = _scale_to_max_side(rgb_u8, 256)
    wh, ww = work.shape[:2]
    gray_f = (0.2126 * work[..., 0] + 0.7152 * work[..., 1] + 0.0722 * work[..., 2]).astype(np.float32)
    gray_u8 = np.clip(np.round(gray_f), 0, 255).astype(np.uint8)
    face_count, face_area_pct, face_map = _detect_faces_gray(gray_u8, face_cascade)

    if unisal_model is not None:
        try:
            import torch

            in_h, in_w = 288, 384
            sc = min(in_w / float(w), in_h / float(h))
            nw = max(1, min(in_w, int(round(w * sc))))
            nh = max(1, min(in_h, int(round(h * sc))))
            pl = (in_w - nw) // 2
            pt = (in_h - nh) // 2
            canvas = np.full((in_h, in_w, 3), (124, 116, 104), dtype=np.uint8)  # ImageNet mean fill
            canvas[pt : pt + nh, pl : pl + nw] = _resize_rgb(rgb_u8, nw, nh)

            ten = torch.from_numpy(canvas).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.0
            mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
            ten = ((ten - mean) / std).unsqueeze(0).unsqueeze(0)  # [1, 1, 3, H, W]

            fwd_params = set(inspect.signature(unisal_model.forward).parameters.keys())
            kwargs: Dict[str, Any] = {}
            if "source" in fwd_params:
                kwargs["source"] = "SALICON"
            if "static" in fwd_params:
                kwargs["static"] = True
            with torch.inference_mode():
                try:
                    out = unisal_model(ten, **kwargs)
                except Exception:
                    out = unisal_model(ten)
                if isinstance(out, (list, tuple)):
                    out = out[0]
                sal_t = torch.exp(out.float()).squeeze()
                if sal_t.ndim > 2:
                    sal_t = sal_t[0]
                sal_full = sal_t.cpu().numpy()
            sal_full = _resize_gray_float(sal_full, in_w, in_h)
            cropped = sal_full[pt : pt + nh, pl : pl + nw]
            cropped = np.nan_to_num(cropped, nan=0.0, posinf=0.0, neginf=0.0)
            smin, smax = float(cropped.min()), float(cropped.max())
            norm = (cropped - smin) / max(1e-8, smax - smin)
            return _resize_gray_float(norm, w, h), "unisal_salicon_apache2", face_count, round(face_area_pct, 2)
        except Exception:
            pass

    # CPU-safe fallback: 2D FFT Spectral Residual + CIE L*a*b* center-surround pop-out (+ Haar face boost)
    fft = np.fft.fft2(gray_f)
    log_amp = np.log(np.abs(fft) + 1e-8)
    phase = np.angle(fft)
    residual = log_amp - gaussian_filter(log_amp, sigma=1.2)
    spec_sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    spec_sal = gaussian_filter(spec_sal.astype(np.float32), sigma=max(2.0, min(wh, ww) * 0.025))
    spec_sal = spec_sal / max(1e-8, float(spec_sal.max()))

    lab = rgb_to_lab(work)
    l_mu, a_mu, b_mu = float(lab[..., 0].mean()), float(lab[..., 1].mean()), float(lab[..., 2].mean())
    lab_dist = np.sqrt((lab[..., 0] - l_mu) ** 2 + (lab[..., 1] - a_mu) ** 2 + (lab[..., 2] - b_mu) ** 2)
    lab_sal = gaussian_filter(lab_dist.astype(np.float32), sigma=max(2.0, min(wh, ww) * 0.03))
    lab_sal = lab_sal / max(1e-8, float(lab_sal.max()))

    sal = 0.50 * spec_sal + 0.50 * lab_sal
    if face_count > 0:
        sal = 0.55 * sal + 0.45 * face_map
        backend = "fft_lab_haar_cpu"
    else:
        backend = "fft_lab_cpu"

    sal = np.nan_to_num(sal, nan=0.0, posinf=1.0, neginf=0.0)
    smin, smax = float(sal.min()), float(sal.max())
    norm = (sal - smin) / max(1e-8, smax - smin)
    return _resize_gray_float(norm, w, h), backend, face_count, round(face_area_pct, 2)


def compute_clarity_and_region_masses(
    sal_map: np.ndarray,
    hard_mask: np.ndarray,
    caution_mask: np.ndarray,
    secondary_crop_mask: np.ndarray,
) -> Dict[str, float]:
    """Computes entropy-based focal clarity (0-100) + hard UI / caution / cross-crop saliency mass %."""
    p = np.nan_to_num(np.asarray(sal_map, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    p = np.clip(p, 0.0, None)
    # Downsample to <=128 max side for fast, scale-invariant entropy comparability across aspects
    ph, pw = p.shape
    sc = min(1.0, 128.0 / max(1.0, float(max(ph, pw))))
    if sc < 1.0:
        nw, nh = max(8, int(round(pw * sc))), max(8, int(round(ph * sc)))
        p_ent = np.clip(_resize_gray_float(p.astype(np.float32), nw, nh), 0.0, None).astype(np.float64)
    else:
        p_ent = p
    et = float(p_ent.sum())
    if et <= 1e-12:
        p_ent = np.full_like(p_ent, 1.0 / p_ent.size)
    else:
        p_ent /= et
    ent = -float(np.sum(p_ent * np.log2(p_ent + 1e-12)))
    max_ent = math.log2(max(2, p_ent.size))
    clarity = float(np.clip(100.0 * (1.0 - ent / max_ent), 0.0, 100.0))

    tot = float(p.sum())
    if tot <= 1e-12:
        p = np.full_like(p, 1.0 / p.size)
    else:
        p /= tot

    hard_pct = float(np.clip(p[hard_mask].sum() * 100.0, 0.0, 100.0))
    caution_pct = float(np.clip(p[caution_mask].sum() * 100.0, 0.0, 100.0))
    crop_pct = float(np.clip(p[secondary_crop_mask].sum() * 100.0, 0.0, 100.0))
    return {
        "focal_clarity": round(clarity, 1),
        "ui_hard_collision_pct": round(hard_pct, 1),
        "ui_caution_collision_pct": round(caution_pct, 1),
        "cross_crop_loss_pct": round(crop_pct, 1),
    }


def count_focal_peaks(sal_map: np.ndarray) -> int:
    """Counts distinct salient local maxima >= 42% of peak saliency (Rule of <=3 focal elements)."""
    sm = _resize_gray_float(sal_map, 96, max(48, int(round(96 * sal_map.shape[0] / max(1, sal_map.shape[1])))))
    sm = gaussian_filter(np.nan_to_num(sm, nan=0.0, posinf=0.0, neginf=0.0), sigma=2.0)
    mx = float(sm.max())
    if mx <= 1e-6:
        return 0
    fp = max(7, int(round(min(sm.shape) * 0.15)) | 1)
    local_max = (sm == maximum_filter(sm, size=fp)) & (sm >= 0.42 * mx)
    return int(np.sum(local_max))


def pack_single_saliency_grid(sal_map: np.ndarray, max_dim: int = 64) -> Dict[str, Any]:
    """Packs one static saliency map into native-aspect RFC 1950 zlib(9) base64 uint8."""
    h, w = sal_map.shape[:2]
    sc = min(1.0, float(max_dim) / max(1.0, float(max(h, w))))
    out_w = max(16, min(max_dim, int(round(w * sc))))
    out_h = max(16, min(max_dim, int(round(h * sc))))
    grid = _resize_gray_float(sal_map, out_w, out_h)
    grid = np.nan_to_num(grid, nan=0.0, posinf=1.0, neginf=0.0)
    gmin, gmax = float(grid.min()), float(grid.max())
    norm = (grid - gmin) / max(1e-8, gmax - gmin)
    u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
    b64 = base64.b64encode(zlib.compress(u8.tobytes(), level=9)).decode("ascii")
    return {
        "saliency_grid_b64": b64,
        "saliency_w": int(out_w),
        "saliency_h": int(out_h),
    }


# --- 5. Dual-Scale Mobile OCR + Title Redundancy + UI Box Collision ---

def compute_title_redundancy(ocr_words: Sequence[str], headline_or_title: str) -> Tuple[float, bool]:
    """Computes Unicode token overlap % between on-image text and headline/title."""
    if not ocr_words or not str(headline_or_title or "").strip():
        return 0.0, False
    o_set = set(_unicode_tokenize(" ".join(ocr_words)))
    t_set = set(_unicode_tokenize(headline_or_title))
    if not o_set:
        return 0.0, False
    pct = round((len(o_set & t_set) / len(o_set)) * 100.0, 1)
    return pct, bool(pct >= 60.0)


def _extract_rapidocr_items(ocr_engine: Any, img_bgr: np.ndarray) -> List[Tuple[str, Tuple[float, float, float, float]]]:
    """Normalizes RapidOCR v2/v3 return formats into [(text, (x0, y0, x1, y1)), ...]."""
    h, w = img_bgr.shape[:2]
    res = ocr_engine(img_bgr)
    items: List[Tuple[str, Tuple[float, float, float, float]]] = []
    if res is None:
        return items
    # RapidOCR v3 returns an object with .boxes / .txts
    if hasattr(res, "txts") and hasattr(res, "boxes") and res.txts is not None and res.boxes is not None:
        for txt, box in zip(res.txts, res.boxes):
            pts = np.asarray(box, dtype=np.float32)
            if pts.ndim == 2 and pts.shape[1] >= 2:
                x0 = float(np.clip(pts[:, 0].min() / max(1, w), 0.0, 1.0))
                y0 = float(np.clip(pts[:, 1].min() / max(1, h), 0.0, 1.0))
                x1 = float(np.clip(pts[:, 0].max() / max(1, w), 0.0, 1.0))
                y1 = float(np.clip(pts[:, 1].max() / max(1, h), 0.0, 1.0))
                t = str(txt or "").strip()
                if t:
                    items.append((t, (x0, y0, x1, y1)))
        return items
    # RapidOCR v2 returns (list_of_[box, txt, score], elapse)
    rows = res[0] if isinstance(res, tuple) else res
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) < 2:
                continue
            pts = np.asarray(row[0], dtype=np.float32)
            t = str(row[1] or "").strip()
            if t and pts.ndim == 2 and pts.shape[1] >= 2:
                x0 = float(np.clip(pts[:, 0].min() / max(1, w), 0.0, 1.0))
                y0 = float(np.clip(pts[:, 1].min() / max(1, h), 0.0, 1.0))
                x1 = float(np.clip(pts[:, 0].max() / max(1, w), 0.0, 1.0))
                y1 = float(np.clip(pts[:, 1].max() / max(1, h), 0.0, 1.0))
                items.append((t, (x0, y0, x1, y1)))
    return items


def run_dual_scale_ocr(
    rgb_u8: np.ndarray,
    mobile_w: int,
    headline_or_title: str,
    hard_mask: np.ndarray,
    ocr_engine: Any = None,
) -> Dict[str, Any]:
    """Runs RapidOCR on full-res AND mobile_w-downscaled copy to test real phone legibility."""
    empty = {
        "ocr_available": False,
        "ocr_text": "",
        "ocr_word_count": 0,
        "ocr_boxes_norm": [],
        "ocr_screen_coverage_pct": 0.0,
        "ui_ocr_collision_pct": 0.0,
        "mobile_ocr_survival_pct": 100.0,
        "text_bloat_flag": False,
        "title_redundancy_pct": 0.0,
        "title_redundancy_flag": False,
    }
    if ocr_engine is None:
        return empty
    try:
        full_rgb = _scale_to_max_side(rgb_u8, 1024)
        fh, fw = full_rgb.shape[:2]
        full_items = _extract_rapidocr_items(ocr_engine, full_rgb[:, :, ::-1])

        full_text = " ".join(t for t, _ in full_items).strip()
        full_words = _unicode_tokenize(full_text)
        word_count = len(full_words)

        hm_h, hm_w = hard_mask.shape[:2]
        tot_box_area = 0.0
        coll_area = 0.0
        boxes_norm: List[List[Any]] = []
        occ_mask = np.zeros((hm_h, hm_w), dtype=np.bool_)
        for txt, (x0, y0, x1, y1) in full_items:
            boxes_norm.append([round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4), txt[:60]])
            ix0, ix1 = max(0, min(hm_w, int(round(x0 * hm_w)))), max(0, min(hm_w, int(round(x1 * hm_w))))
            iy0, iy1 = max(0, min(hm_h, int(round(y0 * hm_h)))), max(0, min(hm_h, int(round(y1 * hm_h))))
            if ix1 > ix0 and iy1 > iy0:
                occ_mask[iy0:iy1, ix0:ix1] = True
                box_a = float((ix1 - ix0) * (iy1 - iy0))
                tot_box_area += box_a
                coll_area += float(hard_mask[iy0:iy1, ix0:ix1].sum())

        coverage_pct = float(occ_mask.mean() * 100.0)
        ui_ocr_coll_pct = (coll_area / tot_box_area * 100.0) if tot_box_area > 0 else 0.0

        # Pass 2: real mobile-width downscale -> upscale
        if word_count == 0:
            mob_survival = 100.0
        else:
            mw = max(32, min(fw, int(mobile_w)))
            mh = max(32, int(round(fh * (mw / max(1.0, float(fw))))))
            mob_rgb = _resize_rgb(_resize_rgb(full_rgb, mw, mh), fw, fh)
            mob_items = _extract_rapidocr_items(ocr_engine, mob_rgb[:, :, ::-1])
            mob_words = set(_unicode_tokenize(" ".join(t for t, _ in mob_items)))
            full_set = set(full_words)
            mob_survival = round((len(full_set & mob_words) / max(1, len(full_set))) * 100.0, 1)

        redund_pct, redund_flag = compute_title_redundancy(full_words, headline_or_title)
        return {
            "ocr_available": True,
            "ocr_text": full_text[:180],
            "ocr_word_count": word_count,
            "ocr_boxes_norm": boxes_norm,
            "ocr_screen_coverage_pct": round(coverage_pct, 1),
            "ui_ocr_collision_pct": round(ui_ocr_coll_pct, 1),
            "mobile_ocr_survival_pct": float(mob_survival),
            "text_bloat_flag": bool(word_count > 4),
            "title_redundancy_pct": redund_pct,
            "title_redundancy_flag": redund_flag,
        }
    except Exception:
        return empty


# --- 6. Optional SigLIP 2 Title-Image Complementarity & Competitor Feed Pop-Out ---

def compute_siglip2_title_alignment(
    rgbs: Sequence[np.ndarray],
    headline_or_title: str,
    device: str = "cuda",
) -> List[Optional[float]]:
    """Computes SigLIP 2 cosine alignment between each cover and headline/title (GPU only)."""
    title = str(headline_or_title or "").strip()
    if not rgbs or not title or not device.startswith("cuda"):
        return [None] * len(rgbs)
    model = proc = None
    try:
        import torch
        import torch.nn.functional as F
        from PIL import Image
        from transformers import AutoModel, AutoProcessor

        model_id = "google/siglip2-base-patch16-224"
        proc = AutoProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id).to(device).eval()
        pil_imgs = [Image.fromarray(r) for r in rgbs]
        inputs = proc(text=[title], images=pil_imgs, padding="max_length", truncation=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            out = model(**inputs)
            img_e = F.normalize(out.image_embeds.float(), p=2, dim=-1)
            txt_e = F.normalize(out.text_embeds.float(), p=2, dim=-1)
            sims = (img_e @ txt_e.T).squeeze(-1).cpu().numpy()
        return [round(float(x), 3) for x in np.atleast_1d(sims)]
    except Exception:
        return [None] * len(rgbs)
    finally:
        if model is not None:
            del model
        if proc is not None:
            del proc
        unload_gpu_model()


def _lab_signature(rgb_u8: np.ndarray) -> np.ndarray:
    lab = rgb_to_lab(_scale_to_max_side(rgb_u8, 128))
    return np.array(
        [
            float(lab[..., 0].mean()),
            float(lab[..., 1].mean()),
            float(lab[..., 2].mean()),
            float(lab[..., 0].std()),
            float(lab[..., 1].std()),
            float(lab[..., 2].std()),
        ],
        dtype=np.float64,
    )


def compute_competitor_feed_popout(
    candidate_rgb: np.ndarray,
    competitor_rgbs: Sequence[np.ndarray],
    unisal_model: Any = None,
    device: str = "cpu",
    face_cascade: Any = None,
) -> Dict[str, Any]:
    """Measures CIELAB palette isolation and 3x2 grid-embedded saliency share stolen from competitors."""
    comps = list(competitor_rgbs)[:8]
    if not comps:
        return {
            "competitor_mode": False,
            "feed_color_isolation": None,
            "feed_saliency_share_pct": None,
            "pop_out_lift": None,
        }

    cand_sig = _lab_signature(candidate_rgb)
    comp_sigs = np.stack([_lab_signature(c) for c in comps], axis=0)
    mean_sig = comp_sigs.mean(axis=0)
    # Weighted Euclidean Delta-E-like distance across L*, a*, b* mean & spread
    weights = np.array([0.8, 1.3, 1.3, 0.5, 0.6, 0.6], dtype=np.float64)
    dist = float(np.linalg.norm((cand_sig - mean_sig) * weights))
    color_iso = float(np.clip(dist / 65.0 * 100.0, 0.0, 100.0))

    # Build 3x2 dark-mode feed grid matching candidate orientation (evaluate slots 1 & 4 to cancel center bias)
    ch, cw = candidate_rgb.shape[:2]
    if ch > cw * 1.1:
        tw, th = 120, 180
    elif cw > ch * 1.1:
        tw, th = 180, 102
    else:
        tw, th = 140, 140
    gap = 10
    grid_w = 3 * tw + 4 * gap
    grid_h = 2 * th + 3 * gap
    cand_tile = _resize_rgb(candidate_rgb, tw, th)
    comp_tiles = [_resize_rgb(c, tw, th) for c in comps]

    shares: List[float] = []
    for cand_slot in (1, 4):  # top-center and bottom-center symmetric pair
        canvas = np.full((grid_h, grid_w, 3), 15, dtype=np.uint8)  # #0F0F0F feed canvas
        c_idx = 0
        cand_rect = (0, 0, tw, th)
        for slot in range(6):
            row, col = divmod(slot, 3)
            x0 = gap + col * (tw + gap)
            y0 = gap + row * (th + gap)
            if slot == cand_slot:
                canvas[y0 : y0 + th, x0 : x0 + tw] = cand_tile
                cand_rect = (x0, y0, x0 + tw, y0 + th)
            else:
                canvas[y0 : y0 + th, x0 : x0 + tw] = comp_tiles[c_idx % len(comp_tiles)]
                c_idx += 1
        gsal, _, _, _ = compute_static_saliency(canvas, unisal_model=unisal_model, device=device, face_cascade=face_cascade)
        tot = float(gsal.sum())
        if tot > 1e-8:
            rx0, ry0, rx1, ry1 = cand_rect
            shares.append(float(gsal[ry0:ry1, rx0:rx1].sum() / tot * 100.0))

    avg_share = float(np.mean(shares)) if shares else (100.0 / 6.0)
    lift = avg_share / (100.0 / 6.0)
    return {
        "competitor_mode": True,
        "feed_color_isolation": round(color_iso, 1),
        "feed_saliency_share_pct": round(avg_share, 1),
        "pop_out_lift": round(lift, 2),
    }


# --- 7. Swap-Tested Pairwise Multimodal Tournament + Debiased Bradley-Terry MLE ---

def build_thumbnail_duel_schedule(n: int) -> List[Tuple[int, int]]:
    """Generates exact swap-tested pairs (both (i,j) and (j,i)): full round-robin for <=6, 4-regular for >6."""
    if n <= 1:
        return []
    unordered: List[Tuple[int, int]] = []
    if n <= 6:
        for i in range(n):
            for j in range(i + 1, n):
                unordered.append((i, j))
    else:
        seen = set()
        for step in (1, 2):
            for i in range(n):
                j = (i + step) % n
                a, b = (i, j) if i < j else (j, i)
                if a != b and (a, b) not in seen:
                    seen.add((a, b))
                    unordered.append((a, b))
    schedule: List[Tuple[int, int]] = []
    for a, b in unordered:
        schedule.append((a, b))
        schedule.append((b, a))
    return schedule


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def fit_position_debiased_bt(
    n: int,
    duel_records: Sequence[Dict[str, Any]],
    l2_reg: float = 0.05,
) -> Dict[str, Any]:
    """Fits joint Position-Bias Bradley-Terry MLE: logit P(Left i beats Right j) = (beta_i - beta_j) + gamma_pos."""
    if n <= 0:
        return {
            "bt_strengths": [],
            "bt_win_prob_vs_avg": [],
            "raw_win_rates": [],
            "position_bias_gamma": 0.0,
            "position_bias_left_prob": 50.0,
            "position_bias_label": "No Duels",
            "swap_consistency_pct": 100.0,
            "duel_count": 0,
            "pairwise_matrix": [],
        }

    wins = np.zeros(n, dtype=np.float64)
    played = np.zeros(n, dtype=np.float64)
    valid_duels: List[Tuple[int, int, float, float]] = []  # (left, right, y_left_win, weight)
    by_pair_dir: Dict[Tuple[int, int], str] = {}
    pair_notes: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for rec in duel_records:
        li = int(rec.get("left_idx", -1))
        ri = int(rec.get("right_idx", -1))
        if not (0 <= li < n and 0 <= ri < n and li != ri):
            continue
        w_tok = str(rec.get("winner", "")).strip().upper()
        if w_tok in ("A", "LEFT", "1"):
            y = 1.0
            win_idx, lose_idx = li, ri
            wins[li] += 1.0
            by_pair_dir[(li, ri)] = "LEFT"
        elif w_tok in ("B", "RIGHT", "2"):
            y = 0.0
            win_idx, lose_idx = ri, li
            wins[ri] += 1.0
            by_pair_dir[(li, ri)] = "RIGHT"
        else:
            continue
        played[li] += 1.0
        played[ri] += 1.0
        conf = float(np.clip(float(rec.get("confidence_1_to_5") or 3.0), 1.0, 5.0))
        wt = 0.5 + 0.1 * conf
        valid_duels.append((li, ri, y, wt))
        a, b = (li, ri) if li < ri else (ri, li)
        pair_notes.setdefault((a, b), {})[f"{li}->{ri}"] = {
            "winner_idx": win_idx,
            "loser_idx": lose_idx,
            "winning_element": str(rec.get("winning_element") or ""),
            "loser_fix": str(rec.get("loser_surgical_fix") or ""),
        }

    raw_rates = [round(float(wins[i] / max(1.0, played[i])), 3) if played[i] > 0 else 0.5 for i in range(n)]

    if not valid_duels or n < 2:
        return {
            "bt_strengths": [0.0] * n,
            "bt_win_prob_vs_avg": [50.0] * n,
            "raw_win_rates": raw_rates,
            "position_bias_gamma": 0.0,
            "position_bias_left_prob": 50.0,
            "position_bias_label": "No Duels",
            "swap_consistency_pct": 100.0,
            "duel_count": len(valid_duels),
            "pairwise_matrix": [
                [{"status": "self" if i == j else "none", "score": "—", "note": "", "fix": ""} for j in range(n)]
                for i in range(n)
            ],
        }

    wt_arr = np.array([d[3] for d in valid_duels], dtype=np.float64)
    wt_arr /= max(1e-8, float(wt_arr.mean()))
    left_arr = np.array([d[0] for d in valid_duels], dtype=np.int64)
    right_arr = np.array([d[1] for d in valid_duels], dtype=np.int64)
    y_arr = np.array([d[2] for d in valid_duels], dtype=np.float64)

    def _nll_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        beta = params[:n]
        gamma = params[n]
        logits = beta[left_arr] - beta[right_arr] + gamma
        # Numerically stable logistic loss: log(1 + exp(logits)) - y * logits
        loss_vec = np.logaddexp(0.0, logits) - y_arr * logits
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        diff = (probs - y_arr) * wt_arr

        b_sum = float(beta.sum())
        nll = (
            float(np.dot(loss_vec, wt_arr))
            + 0.5 * l2_reg * float(np.dot(beta, beta) + gamma * gamma)
            + 0.5 * b_sum * b_sum  # gauge fix keeps BFGS Hessian strictly positive definite
        )
        grad = np.zeros_like(params)
        np.add.at(grad[:n], left_arr, diff)
        np.add.at(grad[:n], right_arr, -diff)
        grad[:n] += l2_reg * beta + b_sum
        grad[n] = float(diff.sum()) + l2_reg * gamma
        return nll, grad

    x0 = np.zeros(n + 1, dtype=np.float64)
    opt = minimize(_nll_and_grad, x0, jac=True, method="BFGS")
    beta = opt.x[:n] - float(opt.x[:n].mean())
    gamma = float(opt.x[n])
    left_prob = round(_sigmoid(gamma) * 100.0, 1)
    if abs(gamma) < 0.25:
        pos_label = "Unbiased"
    elif gamma > 0:
        pos_label = "Left Bias (Stripped)"
    else:
        pos_label = "Right Bias (Stripped)"

    # Swap-consistency across unordered pairs judged in BOTH directions
    consistent = 0
    swap_total = 0
    matrix: List[List[Dict[str, Any]]] = []
    for i in range(n):
        row_cells: List[Dict[str, Any]] = []
        for j in range(n):
            if i == j:
                row_cells.append({"status": "self", "score": "—", "note": "", "fix": ""})
                continue
            i_wins = 0
            j_wins = 0
            sample_note = ""
            sample_fix = ""
            a, b = (i, j) if i < j else (j, i)
            d_ij = by_pair_dir.get((i, j))
            d_ji = by_pair_dir.get((j, i))
            if d_ij is not None:
                if d_ij == "LEFT":
                    i_wins += 1
                else:
                    j_wins += 1
                info = pair_notes.get((a, b), {}).get(f"{i}->{j}", {})
                sample_note = sample_note or info.get("winning_element", "")
                sample_fix = sample_fix or info.get("loser_fix", "")
            if d_ji is not None:
                if d_ji == "RIGHT":
                    i_wins += 1
                else:
                    j_wins += 1
                info = pair_notes.get((a, b), {}).get(f"{j}->{i}", {})
                sample_note = sample_note or info.get("winning_element", "")
                sample_fix = sample_fix or info.get("loser_fix", "")
            if i < j and d_ij is not None and d_ji is not None:
                swap_total += 1
                if i_wins == 2 or j_wins == 2:
                    consistent += 1
            if i_wins + j_wins == 0:
                status = "none"
                score_txt = "—"
            elif i_wins > j_wins:
                status = "win"
                score_txt = f"{i_wins}-{j_wins}"
            elif j_wins > i_wins:
                status = "loss"
                score_txt = f"{i_wins}-{j_wins}"
            else:
                status = "split"
                score_txt = f"{i_wins}-{j_wins}"
            row_cells.append({"status": status, "score": score_txt, "note": sample_note, "fix": sample_fix})
        matrix.append(row_cells)

    swap_pct = round((consistent / swap_total) * 100.0, 1) if swap_total > 0 else 100.0
    return {
        "bt_strengths": [round(float(b), 4) for b in beta],
        "bt_win_prob_vs_avg": [round(_sigmoid(float(b)) * 100.0, 1) for b in beta],
        "raw_win_rates": raw_rates,
        "position_bias_gamma": round(gamma, 3),
        "position_bias_left_prob": left_prob,
        "position_bias_label": pos_label,
        "swap_consistency_pct": swap_pct,
        "duel_count": len(valid_duels),
        "pairwise_matrix": matrix,
    }


def _compute_physics_score(rec: Dict[str, Any]) -> float:
    """Combines deterministic pre-attentive physics metrics into a 0-100 score."""
    clarity = float(rec.get("focal_clarity") or 0.0)
    clutter = float(rec.get("visual_clutter_score") or 50.0)
    # Sweet-spot clutter curve peaks around 38; high clutter (>65) drops sharply
    clutter_opt = 100.0 * math.exp(-0.5 * ((clutter - 38.0) / 26.0) ** 2)
    if clutter > 65.0:
        clutter_opt *= max(0.25, 1.0 - (clutter - 65.0) / 55.0)

    peaks = int(rec.get("focal_peak_count") or 1)
    peak_score = 100.0 if 1 <= peaks <= 3 else max(25.0, 100.0 - (peaks - 3) * 18.0)

    squint = float(rec.get("mobile_squint_pct") or 50.0)
    mob_ocr = float(rec.get("mobile_ocr_survival_pct") or 100.0)
    dual_edge = float(rec.get("dual_mode_survival_score") or 50.0)

    ui_hard = float(rec.get("ui_hard_collision_pct") or 0.0)
    ui_ocr = float(rec.get("ui_ocr_collision_pct") or 0.0)
    crop_loss = float(rec.get("cross_crop_loss_pct") or 0.0)
    safety = max(0.0, 100.0 - (ui_hard * 1.6 + ui_ocr * 1.4 + crop_loss * 0.7))

    text_score = 100.0
    if rec.get("ocr_available"):
        wc = int(rec.get("ocr_word_count") or 0)
        if wc > 4:
            text_score -= min(45.0, (wc - 4) * 10.0)
        if rec.get("title_redundancy_flag"):
            text_score -= 22.0
    text_score = max(0.0, text_score)

    compliance_pen = 0.0
    if not rec.get("aspect_ok", True):
        compliance_pen += 8.0
    if not rec.get("resolution_ok", True):
        compliance_pen += 6.0

    oversat = float(rec.get("oversaturation_pct") or 0.0)
    sat_pen = max(0.0, (oversat - 35.0) * 0.5)

    base = (
        0.22 * clarity
        + 0.16 * clutter_opt
        + 0.10 * peak_score
        + 0.13 * squint
        + 0.09 * mob_ocr
        + 0.10 * dual_edge
        + 0.12 * safety
        + 0.08 * text_score
        - compliance_pen
        - sat_pen
    )
    if rec.get("competitor_mode") and rec.get("feed_saliency_share_pct") is not None:
        iso = float(rec.get("feed_color_isolation") or 50.0)
        share = float(rec.get("feed_saliency_share_pct") or 16.7)
        pop_bonus = float(np.clip((share - 16.67) * 0.9 + (iso - 45.0) * 0.12, -8.0, 10.0))
        base += pop_bonus

    return round(float(np.clip(base, 0.0, 100.0)), 1)


def _build_surgical_fixes(
    rec: Dict[str, Any],
    vlm_fixes: Sequence[str],
) -> List[Dict[str, str]]:
    """Merges deterministic physics alerts with VLM loser critiques into deduplicated HIGH/MED/LOW edits."""
    fixes: List[Dict[str, str]] = []
    seen = set()

    def _add(sev: str, cat: str, msg: str) -> None:
        key = cat
        if key in seen and cat != "VLM_CRITIQUE":
            return
        if msg.strip().lower() in seen:
            return
        seen.add(key)
        seen.add(msg.strip().lower())
        fixes.append({"severity": sev, "category": cat, "fix": msg.strip()})

    if rec.get("ui_ocr_collision_pct", 0.0) >= 15.0:
        _add("HIGH", "UI_OCR_COLLISION", f"{rec['ui_ocr_collision_pct']:.0f}% of text sits under platform UI overlay — move text into safe core.")
    if rec.get("ui_hard_collision_pct", 0.0) >= 18.0:
        _add("HIGH", "UI_SALIENCY_COLLISION", f"{rec['ui_hard_collision_pct']:.0f}% of eye-tracking mass is blocked by badges/duration/crops — shift focal subject inward.")
    if rec.get("dark_mode_bleed"):
        _add("HIGH", "DARK_EDGE_BLEED", "Dark borders bleed into Dark Mode (#0F0F0F) feeds — add rim light, soft outer glow, or lighter edge framing.")
    if rec.get("light_mode_bleed"):
        _add("MED", "LIGHT_EDGE_BLEED", "Bright borders wash out on Light Mode (#FFFFFF) feeds — darken outer vignette or add subtle border contrast.")
    if rec.get("ocr_available") and rec.get("text_bloat_flag"):
        _add("HIGH", "TEXT_BLOAT", f"{rec['ocr_word_count']} words detected (optimal 0–4) — cut copy to a punchy 2–4 word visual hook.")
    if rec.get("ocr_available") and rec.get("mobile_ocr_survival_pct", 100.0) < 70.0:
        _add("HIGH", "MOBILE_LEGIBILITY", f"Only {rec['mobile_ocr_survival_pct']:.0f}% of text survives mobile squint downscale — increase font size & stroke contrast.")
    if rec.get("title_redundancy_flag"):
        _add("MED", "TITLE_REDUNDANCY", f"{rec['title_redundancy_pct']:.0f}% of cover text repeats the title verbatim — make text complement or prove the title instead.")
    if rec.get("visual_clutter_score", 0.0) > 65.0:
        _add("MED", "HIGH_CLUTTER", f"Visual clutter {rec['visual_clutter_score']:.0f}/100 (>65 hurts 200ms gist) — blur/darken background to isolate hero subject.")
    if rec.get("focal_peak_count", 1) > 4:
        _add("MED", "TOO_MANY_FOCALS", f"{rec['focal_peak_count']} competing focal hotspots — remove secondary props so eyes lock onto 1–3 elements.")
    if rec.get("cross_crop_loss_pct", 0.0) >= 22.0:
        _add("MED", "CROSS_CROP_LOSS", f"{rec['cross_crop_loss_pct']:.0f}% of focal attention gets sliced off in secondary grid/card crop — pull subject toward center.")
    for warn in rec.get("compliance_warnings") or []:
        _add("LOW", f"COMPLIANCE_{len(fixes)}", warn)
    if (rec.get("clickbait_risk_mean") or 0.0) >= 65.0:
        _add("HIGH", "CLICKBAIT_RISK", f"High clickbait risk ({rec['clickbait_risk_mean']:.0f}/100) — may lose Watch Time Share / post-click trust despite raw clicks.")
    if rec.get("oversaturation_pct", 0.0) > 45.0:
        _add("LOW", "OVERSATURATION", f"{rec['oversaturation_pct']:.0f}% neon-oversaturated pixels kill pop-out — desaturate background and save color for 1 accent.")
    for vf in vlm_fixes[:3]:
        if vf and str(vf).strip():
            _add("MED", "VLM_CRITIQUE", str(vf).strip())

    rank_order = {"HIGH": 0, "MED": 1, "LOW": 2}
    fixes.sort(key=lambda d: rank_order.get(d["severity"], 3))
    return fixes[:6]


_THUMB_DUEL_SYS = (
    "You are a ruthless visual-packaging strategist trained on empirical eye-tracking, "
    "YouTube Watch Time Share A/B tests, Google Discover CTR, and mobile scroll-stop science. "
    "Never reward generic pretty aesthetics or deceptive clickbait. "
    "Reward 200ms pre-attentive clarity, single focal anchor, mobile legibility, non-redundant curiosity gap, "
    "and honest click-promise integrity. Output STRICT JSON ONLY."
)


def run_thumbnail_ab_duel(
    image_paths: Sequence[Path | str],
    surface: str = "AUTO_UNIVERSAL",
    niche: str = "general",
    headline_or_title: str = "",
    content_premise: str = "",
    llm: Any = None,
    competitor_paths: Sequence[Path | str] = (),
    device: str = "cpu",
    unisal_repo_dir: str = "/content/unisal",
    vision_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Full Universal Visual Cover & Thumbnail Audit + Swap-Tested Debiased Bradley-Terry Tournament."""
    paths = [Path(p) for p in image_paths]
    if not paths:
        raise ValueError("run_thumbnail_ab_duel requires at least 1 image path.")

    sk = _resolve_surface_key(surface)
    spec = THUMBNAIL_SURFACES_2026[sk]
    title_str = str(headline_or_title or "").strip()
    premise_str = str(content_premise or "").strip()

    # Load all candidate & optional competitor images
    rgbs = [load_image_rgb(p) for p in paths]
    comp_rgbs = [load_image_rgb(p) for p in list(competitor_paths)[:8] if Path(p).exists()]

    # Lazy-load optional UNISAL (GPU), RapidOCR (CPU), OpenCV Haar cascade (CPU)
    unisal_model = None
    if device.startswith("cuda"):
        try:
            from .signals import load_unisal_patched

            unisal_model = load_unisal_patched(unisal_repo_dir, device=device)
        except Exception:
            unisal_model = None

    face_cascade = _load_haar_cascade()
    ocr_engine = None
    try:
        from rapidocr import RapidOCR  # type: ignore[import-not-found]

        ocr_engine = RapidOCR()
    except Exception:
        ocr_engine = None

    # Pass 1: Deterministic Visual Physics + Static Eye-Tracking + Dual-Scale OCR + Pop-Out
    records: List[Dict[str, Any]] = []
    preview_data_urls: List[str] = []
    vlm_data_urls: List[str] = []
    saliency_backend = "fft_lab_cpu"

    for idx, (p, rgb) in enumerate(zip(paths, rgbs)):
        h, w = rgb.shape[:2]
        aspect_info = classify_aspect_ratio(w, h)
        comp_info = evaluate_surface_compliance(w, h, sk)
        hard_m, caution_m, crop_m, crop_norm = resolve_surface_masks(h, w, sk)

        lab = rgb_to_lab(_scale_to_max_side(rgb, 320))
        clutter = compute_visual_clutter_metrics(rgb)
        edge = compute_dual_mode_edge_contrast(lab)
        squint_pct = compute_mobile_squint_structure(rgb, mobile_w=int(spec["mobile_squint_w"]))

        sal_map, s_back, face_count, face_area_pct = compute_static_saliency(
            rgb, unisal_model=unisal_model, device=device, face_cascade=face_cascade
        )
        saliency_backend = s_back
        masses = compute_clarity_and_region_masses(sal_map, hard_m, caution_m, crop_m)
        focal_peaks = count_focal_peaks(sal_map)
        sal_pack = pack_single_saliency_grid(sal_map, max_dim=64)

        ocr_info = run_dual_scale_ocr(rgb, int(spec["mobile_squint_w"]), title_str, hard_m, ocr_engine=ocr_engine)
        pop_info = compute_competitor_feed_popout(
            rgb, comp_rgbs, unisal_model=unisal_model, device=device, face_cascade=face_cascade
        )

        prev_url = encode_image_data_url(rgb, max_side=640, quality=82)
        vlm_url = encode_image_data_url(rgb, max_side=512, quality=80)
        preview_data_urls.append(prev_url)
        vlm_data_urls.append(vlm_url)

        records.append(
            {
                "orig_idx": idx,
                "filename": p.name,
                "width": int(w),
                "height": int(h),
                **aspect_info,
                **comp_info,
                "secondary_crop_norm": crop_norm,
                "secondary_crop_label": spec["secondary_crop_label"],
                **clutter,
                **edge,
                "mobile_squint_pct": squint_pct,
                "saliency_backend": s_back,
                "face_count": face_count,
                "face_area_pct": face_area_pct,
                **masses,
                "focal_peak_count": focal_peaks,
                "saliency_pack": sal_pack,
                **ocr_info,
                **pop_info,
                "siglip2_title_align": None,
                "preview_data_url": prev_url,
            }
        )

    # Free UNISAL before loading SigLIP 2 (never co-reside!)
    if unisal_model is not None:
        del unisal_model
        unload_gpu_model()

    # Optional SigLIP 2 title-image alignment on GPU
    aligns = compute_siglip2_title_alignment(rgbs, title_str, device=device)
    for rec, al in zip(records, aligns):
        rec["siglip2_title_align"] = al

    # Pass 2: Swap-Tested Multimodal Pairwise Duels (DeepSeek V4.1-Flash / OpenAI-compat VLM)
    n = len(records)
    duel_records: List[Dict[str, Any]] = []
    vlm_used = False
    vlm_fixes_by_idx: Dict[int, List[str]] = {i: [] for i in range(n)}
    vlm_wins_by_idx: Dict[int, List[str]] = {i: [] for i in range(n)}
    clickbait_by_idx: Dict[int, List[float]] = {i: [] for i in range(n)}
    single_critique = ""

    can_judge = llm is not None and hasattr(llm, "judge_multimodal_json_batch")
    if can_judge and n >= 2:
        schedule = build_thumbnail_duel_schedule(n)
        prompt_items: List[Tuple[str, str, Sequence[str]]] = []
        title_line = f'Headline / Title: "{title_str}"\n' if title_str else "Headline / Title: (none provided — judge standalone visual clarity & scroll-stop)\n"
        prem_line = f'Content Premise: "{premise_str}"\n' if premise_str else ""
        for li, ri in schedule:
            usr_p = (
                f"Compare Image A (FIRST image) vs Image B (SECOND image) as {spec['vlm_context']}.\n"
                f"Niche: {niche}\n{title_line}{prem_line}"
                "Evaluate: (1) 200ms pre-attentive scroll-stop & focal clarity, "
                "(2) mobile thumbnail legibility, (3) non-redundant curiosity gap with title, "
                "(4) honest click-promise integrity (penalize misleading/over-shocked clickbait that hurts Watch Time Share).\n"
                "Return strict JSON matching:\n"
                '{"winner": "A" | "B", "confidence_1_to_5": 1-5, '
                '"clickbait_risk_a_0_100": 0-100, "clickbait_risk_b_0_100": 0-100, '
                '"winning_element": "<=16 words explaining why winner beats loser", '
                '"loser_surgical_fix": "<=18 words concrete Canva/Photoshop fix for the loser"}'
            )
            prompt_items.append((_THUMB_DUEL_SYS, usr_p, (vlm_data_urls[li], vlm_data_urls[ri])))

        raw_outs = llm.judge_multimodal_json_batch(
            prompt_items, vision_model=vision_model, max_new_tokens=320, temperature=0.25
        )
        for (li, ri), res in zip(schedule, raw_outs):
            if not isinstance(res, dict) or res.get("_parse_error"):
                continue
            w_tok = str(res.get("winner") or "").strip().upper()
            if w_tok not in ("A", "B", "LEFT", "RIGHT"):
                continue
            vlm_used = True
            cb_a = res.get("clickbait_risk_a_0_100")
            cb_b = res.get("clickbait_risk_b_0_100")
            if cb_a is not None:
                try:
                    clickbait_by_idx[li].append(float(np.clip(float(cb_a), 0.0, 100.0)))
                except (TypeError, ValueError):
                    pass
            if cb_b is not None:
                try:
                    clickbait_by_idx[ri].append(float(np.clip(float(cb_b), 0.0, 100.0)))
                except (TypeError, ValueError):
                    pass
            is_left_win = w_tok in ("A", "LEFT")
            win_i, lose_i = (li, ri) if is_left_win else (ri, li)
            win_el = str(res.get("winning_element") or "").strip()
            lose_fx = str(res.get("loser_surgical_fix") or "").strip()
            if win_el and win_el not in vlm_wins_by_idx[win_i]:
                vlm_wins_by_idx[win_i].append(win_el)
            if lose_fx and lose_fx not in vlm_fixes_by_idx[lose_i]:
                vlm_fixes_by_idx[lose_i].append(lose_fx)
            duel_records.append(
                {
                    "left_idx": li,
                    "right_idx": ri,
                    "winner": "A" if is_left_win else "B",
                    "confidence_1_to_5": res.get("confidence_1_to_5", 3),
                    "winning_element": win_el,
                    "loser_surgical_fix": lose_fx,
                }
            )
    elif can_judge and n == 1:
        title_line = f'Headline / Title: "{title_str}"\n' if title_str else ""
        prem_line = f'Content Premise: "{premise_str}"\n' if premise_str else ""
        usr_p = (
            f"Audit this single image as {spec['vlm_context']}.\nNiche: {niche}\n{title_line}{prem_line}"
            'Return strict JSON: {"clickbait_risk_0_100": 0-100, "strength": "<=16 words", "surgical_fix": "<=18 words"}'
        )
        outs = llm.judge_multimodal_json_batch(
            [(_THUMB_DUEL_SYS, usr_p, (vlm_data_urls[0],))], vision_model=vision_model, max_new_tokens=220, temperature=0.25
        )
        if outs and isinstance(outs[0], dict) and not outs[0].get("_parse_error"):
            vlm_used = True
            cb = outs[0].get("clickbait_risk_0_100")
            if cb is not None:
                try:
                    clickbait_by_idx[0].append(float(np.clip(float(cb), 0.0, 100.0)))
                except (TypeError, ValueError):
                    pass
            single_critique = str(outs[0].get("strength") or "")
            if outs[0].get("surgical_fix"):
                vlm_fixes_by_idx[0].append(str(outs[0]["surgical_fix"]))

    bt = fit_position_debiased_bt(n, duel_records)

    # Combine physics + position-debiased BT + anti-clickbait penalty
    for i, rec in enumerate(records):
        phys = _compute_physics_score(rec)
        cb_list = clickbait_by_idx[i]
        cb_mean = round(float(np.mean(cb_list)), 1) if cb_list else None
        bt_prob = float(bt["bt_win_prob_vs_avg"][i]) if vlm_used and n >= 2 else None
        if bt_prob is not None:
            cb_pen = 0.12 * max(0.0, float(cb_mean or 0.0) - 55.0)
            final = float(np.clip(0.55 * bt_prob + 0.45 * phys - cb_pen, 0.0, 100.0))
        else:
            cb_pen = 0.12 * max(0.0, float(cb_mean or 0.0) - 55.0)
            final = float(np.clip(phys - cb_pen, 0.0, 100.0))

        rec["physics_score"] = phys
        rec["bt_strength"] = bt["bt_strengths"][i]
        rec["bt_win_prob_vs_avg"] = bt_prob
        rec["raw_duel_win_rate"] = bt["raw_win_rates"][i] if vlm_used and n >= 2 else None
        rec["clickbait_risk_mean"] = cb_mean
        rec["final_score"] = round(final, 1)
        rec["vlm_winning_elements"] = vlm_wins_by_idx[i][:3] if vlm_wins_by_idx[i] else ([single_critique] if single_critique else [])
        rec["surgical_fixes"] = _build_surgical_fixes(rec, vlm_fixes_by_idx[i])

    # Sort descending by final_score & remap matrix indices to ranked order!
    order = sorted(range(n), key=lambda k: records[k]["final_score"], reverse=True)
    ranked: List[Dict[str, Any]] = []
    for r_pos, orig_i in enumerate(order):
        item = dict(records[orig_i])
        item["rank"] = r_pos + 1
        fs = item["final_score"]
        if r_pos < min(3, n) and fs >= 55.0:
            item["verdict"] = "TOP_CONTENDER"
        elif fs >= 42.0:
            item["verdict"] = "FIX_BEFORE_PUBLISH"
        else:
            item["verdict"] = "KILL_OR_REDESIGN"
        ranked.append(item)

    reordered_matrix: List[List[Dict[str, Any]]] = []
    if bt["pairwise_matrix"]:
        for oi in order:
            reordered_matrix.append([bt["pairwise_matrix"][oi][oj] for oj in order])

    comp_previews = [
        {"filename": Path(p).name, "data_url": encode_image_data_url(rgb, max_side=360, quality=78)}
        for p, rgb in zip(list(competitor_paths)[:8], comp_rgbs)
    ]

    return {
        "surface_key": sk,
        "surface_label": spec["label"],
        "mobile_squint_w": int(spec["mobile_squint_w"]),
        "niche": niche,
        "headline_or_title": title_str,
        "content_premise": premise_str,
        "saliency_backend": saliency_backend,
        "competitor_count": len(comp_rgbs),
        "competitors": comp_previews,
        "vlm_used": vlm_used,
        "vlm_model": (vision_model or getattr(llm, "model", "")) if vlm_used else "",
        "tournament": {
            "duel_count": bt["duel_count"],
            "swap_consistency_pct": bt["swap_consistency_pct"],
            "position_bias_gamma": bt["position_bias_gamma"],
            "position_bias_left_prob": bt["position_bias_left_prob"],
            "position_bias_label": bt["position_bias_label"],
            "pairwise_matrix": reordered_matrix,
        },
        "surfaces": {
            k: {
                "label": v["label"],
                "short_label": v["short_label"],
                "mobile_squint_w": v["mobile_squint_w"],
                "hard_masks": v["hard_masks"],
                "caution_masks": v["caution_masks"],
                "secondary_crop_norm": v["secondary_crop_norm"],
                "secondary_crop_label": v["secondary_crop_label"],
            }
            for k, v in THUMBNAIL_SURFACES_2026.items()
        },
        "thumbnails": ranked,
    }
