"""Commercial-safe multimodal signal extraction layer (peak VRAM < 3.5 GB).

Every model is non-gated and commercially permissive (MIT / Apache-2.0 / BSD-3 / ISC):
  - ASR + word timestamps: faster-whisper large-v3-turbo (MIT)
  - Causal world-model surprise: facebook/vjepa2-vitl-fpc64-256 (MIT)
  - 30-fps video saliency: rdroste/unisal (Apache-2.0) + FFT/motion/OpenCV Haar fallback
  - Visual-verbal tension: google/siglip2-{base,so400m} (Apache-2.0)
  - Cut cadence: PySceneDetect v0.6 AdaptiveDetector (BSD-3)
  - OCR reading load: RapidOCR v3 ONNX CPU (Apache-2.0)
  - Audio dynamics & dead-air: librosa + ffmpeg (ISC / BSD)

All GPU dependencies are imported lazily inside stage functions so pure-Python/NumPy
helpers and unit tests execute cleanly without a local GPU.
"""

from __future__ import annotations

import base64
import inspect
import json
import math
import subprocess
import sys
import wave
import zlib
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .colab_runtime import (
    SAFE_ZONES_2026,
    SCHEMA_VERSION,
    HardwareProfile,
    get_dtype_kwargs,
    probe_media,
    unload_gpu_model,
)

# Landscape 16:9 fallback masks (normalized [x0, y0, x1, y1])
_LANDSCAPE_HARD_MASKS = [
    [0.0, 0.0, 1.0, 0.10],  # Top title / channel bar
    [0.0, 0.86, 1.0, 1.0],  # Bottom scrubber / controls
]


def _get_optimal_torch_dtype(device: str = "cuda"):
    """BF16 on Ampere+ (L4/A100/H100), FP16 on Turing (T4 SM 7.5 lacks native BF16 TC)."""
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def build_two_tier_ui_masks(
    h: int,
    w: int,
    platform: str = "UNIVERSAL",
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterizes SAFE_ZONES_2026 Tier-1 Hard and Tier-2 Caution masks onto an (h, w) frame.

    For portrait/square videos (w <= h, including 9:16, 4:5, and 1:1), projects the video
    centered onto the 1080x1920 feed viewport so top/bottom feed bars only penalize pixels
    actually occluded on-screen. Landscape (w > h) uses dedicated 16:9 player masks.
    """
    hard_mask = np.zeros((h, w), dtype=np.bool_)
    caution_mask = np.zeros((h, w), dtype=np.bool_)
    if h <= 0 or w <= 0:
        return hard_mask, caution_mask

    plat_key = platform.upper()
    if w > h and plat_key in ("UNIVERSAL", "TIKTOK", "IG_REELS", "YT_SHORTS"):
        for x0, y0, x1, y1 in _LANDSCAPE_HARD_MASKS:
            hard_mask[int(round(y0 * h)) : int(round(y1 * h)), int(round(x0 * w)) : int(round(x1 * w))] = True
        return hard_mask, caution_mask

    canvas_w, canvas_h = SAFE_ZONES_2026.get("canvas", [1080, 1920])
    scale = min(canvas_w / float(w), canvas_h / float(h))
    ox = (canvas_w - w * scale) * 0.5
    oy = (canvas_h - h * scale) * 0.5

    platforms = SAFE_ZONES_2026["platforms"]
    spec = platforms.get(plat_key, platforms["UNIVERSAL"])

    def _paint_rects(mask: np.ndarray, rect_items: List[Dict[str, Any]]) -> None:
        for m in rect_items:
            if "rect" in m:
                mx0, my0, mx1, my1 = m["rect"]
            else:
                nx0, ny0, nx1, ny1 = m["norm"]
                mx0, my0, mx1, my1 = nx0 * canvas_w, ny0 * canvas_h, nx1 * canvas_w, ny1 * canvas_h
            vx0 = int(round(max(0.0, min(float(w), (mx0 - ox) / scale))))
            vx1 = int(round(max(0.0, min(float(w), (mx1 - ox) / scale))))
            vy0 = int(round(max(0.0, min(float(h), (my0 - oy) / scale))))
            vy1 = int(round(max(0.0, min(float(h), (my1 - oy) / scale))))
            if vx1 > vx0 and vy1 > vy0:
                mask[vy0:vy1, vx0:vx1] = True

    _paint_rects(hard_mask, spec.get("hard_masks_px", []))
    _paint_rects(caution_mask, spec.get("caution_masks_px", []))
    caution_mask = caution_mask & (~hard_mask)
    return hard_mask, caution_mask


def compute_saliency_metrics_from_map(
    sal_map: np.ndarray,
    hard_mask: np.ndarray,
    caution_mask: Optional[np.ndarray] = None,
    prev_centroid: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float, float, float, float, Tuple[float, float]]:
    """Computes clarity (0-100), gaze dispersion (0-1), hard & weighted UI collision %, jump velocity, centroid."""
    p = np.nan_to_num(np.asarray(sal_map, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    p = np.clip(p, 0.0, None)
    total = float(p.sum())
    if total <= 1e-12:
        p = np.full_like(p, 1.0 / p.size)
    else:
        p /= total

    h, w = p.shape
    entropy = -float(np.sum(p * np.log2(p + 1e-12)))
    max_entropy = math.log2(max(2, h * w))
    clarity = float(np.clip(100.0 * (1.0 - entropy / max_entropy), 0.0, 100.0))

    ys = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float64)[None, :]
    cy = float(np.sum(p * ys))
    cx = float(np.sum(p * xs))
    var = float(np.sum(p * ((xs - cx) ** 2 + (ys - cy) ** 2)))
    dispersion = float(np.clip(math.sqrt(max(0.0, var)) / math.sqrt(2.0), 0.0, 1.0))

    jump = 0.0 if prev_centroid is None else float(math.hypot(cx - prev_centroid[0], cy - prev_centroid[1]))

    hard_pct = float(np.clip(p[hard_mask].sum() * 100.0, 0.0, 100.0))
    caution_w = float(SAFE_ZONES_2026.get("caution_weight", 0.35))
    caution_pct = (
        float(np.clip(p[caution_mask].sum() * 100.0, 0.0, 100.0))
        if caution_mask is not None
        else 0.0
    )
    weighted_penalty_pct = float(np.clip(hard_pct + caution_w * caution_pct, 0.0, 100.0))
    return clarity, dispersion, hard_pct, weighted_penalty_pct, jump, (cx, cy)


def _letterbox_saliency_frame(s_f: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Letterbox-pads saliency map into (out_h, out_w) matching 360x640 War Room video proxy."""
    s_f = np.nan_to_num(np.asarray(s_f, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    fh, fw = s_f.shape[:2]
    s_min, s_max = float(s_f.min()), float(s_f.max())
    norm = (s_f - s_min) / (s_max - s_min + 1e-8)

    scale = min(out_w / max(1.0, float(fw)), out_h / max(1.0, float(fh)))
    nw = max(1, min(out_w, int(round(fw * scale))))
    nh = max(1, min(out_h, int(round(fh * scale))))
    pad_l = (out_w - nw) // 2
    pad_t = (out_h - nh) // 2

    canvas = np.zeros((out_h, out_w), dtype=np.float32)
    try:
        import cv2

        sm = cv2.resize(norm, (nw, nh), interpolation=cv2.INTER_AREA if (nw < fw or nh < fh) else cv2.INTER_LINEAR)
    except ImportError:
        yi = np.linspace(0, max(0, fh - 1), nh).astype(int)
        xi = np.linspace(0, max(0, fw - 1), nw).astype(int)
        sm = norm[np.ix_(yi, xi)]
    canvas[pad_t : pad_t + nh, pad_l : pad_l + nw] = sm
    return np.clip(np.round(canvas * 255.0), 0, 255).astype(np.uint8)


def pack_saliency_tensor(
    frames_hw: List[np.ndarray],
    saliency_fps: float,
    out_w: int = 36,
    out_h: int = 64,
) -> Dict[str, Any]:
    """Packs saliency maps into a zlib(9)-compressed base64 uint8 tensor [N, H, W] (RFC 1950)."""
    if not frames_hw:
        empty = np.zeros((1, out_h, out_w), dtype=np.uint8)
        return {
            "saliency_grid_b64": base64.b64encode(zlib.compress(empty.tobytes(), level=9)).decode("ascii"),
            "saliency_fps": float(saliency_fps),
            "saliency_w": out_w,
            "saliency_h": out_h,
            "saliency_frames": 1,
        }

    resized = [_letterbox_saliency_frame(s, out_w, out_h) for s in frames_hw]
    tensor = np.stack(resized, axis=0)  # [N, out_h, out_w] uint8
    compressed = zlib.compress(tensor.tobytes(), level=9)
    return {
        "saliency_grid_b64": base64.b64encode(compressed).decode("ascii"),
        "saliency_fps": round(float(saliency_fps), 3),
        "saliency_w": int(out_w),
        "saliency_h": int(out_h),
        "saliency_frames": int(tensor.shape[0]),
    }


def _safe_video_timing(video_path: str) -> Tuple[float, int, int]:
    """Returns reliable (src_fps, duration_sec, approx_total_frames) even for VFR/WebM."""
    import cv2

    info = probe_media(video_path)
    cap = cv2.VideoCapture(video_path)
    cv_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) if cap.isOpened() else 0.0
    cv_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)) if cap.isOpened() else 0
    if cap.isOpened():
        cap.release()

    avg_fps = float(info.get("avg_fps") or 0.0)
    src_fps = avg_fps if 1.0 <= avg_fps <= 120.0 else (cv_fps if 1.0 <= cv_fps <= 120.0 else 30.0)
    dur_f = float(info.get("duration_sec") or 0.0)
    if dur_f <= 0.0 and cv_frames > 0:
        dur_f = cv_frames / src_fps
    duration_sec = max(1, int(math.ceil(max(0.1, dur_f))))
    total_frames = cv_frames if cv_frames > 0 else max(1, int(round(duration_sec * src_fps)))
    return src_fps, duration_sec, total_frames


def compute_pixel_chaos_per_sec(video_path: str, sample_fps: float = 4.0) -> Tuple[np.ndarray, float, int]:
    """CPU-only Farneback optical flow magnitude + luminance L1 diff aggregated per second."""
    import cv2

    src_fps, duration_sec, _ = _safe_video_timing(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    step = max(1, int(round(src_fps / max(1.0, sample_fps))))
    sec_buckets: List[List[float]] = [[] for _ in range(duration_sec)]

    prev_gray = None
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            h, w = frame.shape[:2]
            new_w = 256
            new_h = max(16, int(round(h * (new_w / max(1, w)))))
            small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray,
                    gray,
                    None,
                    pyr_scale=0.5,
                    levels=3,
                    winsize=15,
                    iterations=3,
                    poly_n=5,
                    poly_sigma=1.2,
                    flags=0,
                )
                mag = np.hypot(flow[..., 0], flow[..., 1])
                diag = math.hypot(new_w, new_h)
                flow_score = float(np.clip((mag.mean() / max(1.0, diag)) * 15.0, 0.0, 2.0))
                luma_diff = float(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)).mean() / 255.0)
                chaos = 0.65 * flow_score + 0.35 * (luma_diff * 4.0)
                sec_idx = min(duration_sec - 1, int(frame_idx / src_fps))
                sec_buckets[sec_idx].append(chaos)
            prev_gray = gray
        frame_idx += 1
    cap.release()

    if frame_idx > 0:
        real_dur = max(1, int(math.ceil(frame_idx / src_fps)))
        if real_dur != duration_sec:
            duration_sec = min(duration_sec, real_dur) if real_dur < duration_sec else real_dur
            while len(sec_buckets) < duration_sec:
                sec_buckets.append([])
            sec_buckets = sec_buckets[:duration_sec]

    pixel_chaos = np.array(
        [float(np.mean(b)) if b else 0.0 for b in sec_buckets],
        dtype=np.float32,
    )
    return pixel_chaos, src_fps, duration_sec


def _sample_rgb_preresized(video_path: str, target_fps: int = 4, size: int = 256) -> Tuple[np.ndarray, int]:
    """Single-pass decode directly into pre-resized RGB uint8 array [N, size, size, 3] (prevents 6 GB 4K RAM spike)."""
    import cv2

    src_fps, duration_sec, _ = _safe_video_timing(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    n_target = max(1, duration_sec * target_fps)
    step = max(1, int(round(src_fps / max(1.0, float(target_fps)))))
    frames: List[np.ndarray] = []
    curr_idx = 0
    last_rgb: Optional[np.ndarray] = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if curr_idx % step == 0:
            fh, fw = frame.shape[:2]
            # Center-crop short-side square then resize to (size, size) matching V-JEPA 2 geometry
            s = min(fh, fw)
            y0 = (fh - s) // 2
            x0 = (fw - s) // 2
            sq = frame[y0 : y0 + s, x0 : x0 + s]
            rgb = cv2.cvtColor(cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            frames.append(rgb)
            last_rgb = rgb
        curr_idx += 1
    cap.release()

    if last_rgb is None:
        last_rgb = np.zeros((size, size, 3), dtype=np.uint8)
    real_dur = max(1, int(math.ceil(max(1, curr_idx) / src_fps))) if curr_idx > 0 else duration_sec
    n_target = max(1, real_dur * target_fps)
    if not frames:
        frames = [last_rgb]
    if len(frames) > n_target:
        frames = frames[:n_target]
    while len(frames) < n_target:
        frames.append(last_rgb)
    return np.stack(frames, axis=0), real_dur


def compute_jepa_surprise_and_chaos(
    video_path: str,
    device: str = "cuda",
    model_id: str = "facebook/vjepa2-vitl-fpc64-256",
    fps: int = 4,
    ctx_sec: int = 3,
    tgt_sec: int = 1,
    eps: float = 0.05,
) -> Dict[str, Any]:
    """Strictly causal zero-leakage V-JEPA 2 world-model surprise with D+1 window reuse & micro-batching.

    Encodes sliding causal clips Z_all[k] covering [k-win, k) ONCE (D+1 encoder forwards instead
    of 2*D!), predicts [s, s+1) purely from Z_all[s] (ZERO future frames inside encoder!), and
    compares FP32 LayerNorm predictions against ground-truth future tubelets Z_all[s+1][:, -n_tgt:].
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoVideoProcessor

    pixel_chaos, src_fps, duration_sec = compute_pixel_chaos_per_sec(video_path, sample_fps=float(fps))
    dtype = _get_optimal_torch_dtype(device)
    processor = AutoVideoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(
        model_id,
        attn_implementation="sdpa",
        **get_dtype_kwargs(dtype),
    ).to(device).eval()

    cfg = model.config
    crop_size = int(getattr(cfg, "crop_size", 256))
    tubelet = int(getattr(cfg, "tubelet_size", 2))
    grid = crop_size // int(getattr(cfg, "patch_size", 16))
    tokens_per_tubelet = grid * grid  # 16 * 16 = 256

    rgb_arr, rgb_dur = _sample_rgb_preresized(video_path, target_fps=fps, size=crop_size)
    duration_sec = min(duration_sec, rgb_dur) if len(pixel_chaos) >= rgb_dur else len(pixel_chaos)
    duration_sec = max(1, duration_sec)
    if len(pixel_chaos) < duration_sec:
        pixel_chaos = np.pad(pixel_chaos, (0, duration_sec - len(pixel_chaos)))
    else:
        pixel_chaos = pixel_chaos[:duration_sec]

    # Single-pass preprocessing into CPU tensor [T_total, 3, H, W] (~94 MB for 60s)
    pv_all = processor(rgb_arr, return_tensors="pt")["pixel_values_videos"][0].to(dtype=dtype).cpu()
    t_tgt = max(tubelet, (tgt_sec * fps // tubelet) * tubelet)  # 4 frames (2 tubelets)
    t_win = max(t_tgt * 2, ((ctx_sec + tgt_sec) * fps // tubelet) * tubelet)  # 16 frames (8 tubelets)
    n_win = (t_win // tubelet) * tokens_per_tubelet
    n_tgt = (t_tgt // tubelet) * tokens_per_tubelet

    # Pad start with repeated Frame 0 so clips[0] spans [-t_win, 0) cleanly.
    pad_head = pv_all[0:1].expand(t_win, -1, -1, -1)
    padded = torch.cat([pad_head, pv_all], dim=0)
    # Build D+1 sliding windows: clips[k] covers [k*fps - t_win, k*fps)
    need_end = duration_sec * fps + t_win
    if padded.shape[0] < need_end:
        tail_pad = padded[-1:].expand(need_end - padded.shape[0], -1, -1, -1)
        padded = torch.cat([padded, tail_pad], dim=0)

    clip_list = [padded[k * fps : k * fps + t_win] for k in range(duration_sec + 1)]
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if (device.startswith("cuda") and torch.cuda.is_available()) else 0.0
    batch_sz = 16 if vram_gb >= 36.0 else (8 if vram_gb >= 20.0 else (4 if vram_gb > 0 else 1))

    surprise_l2 = np.zeros(duration_sec, dtype=np.float32)
    surprise_l1 = np.zeros(duration_sec, dtype=np.float32)
    surprise_cos = np.zeros(duration_sec, dtype=np.float32)
    mode_used = "vjepa2_causal_predictor"
    z_all_cpu: List[torch.Tensor] = []

    def _encode_all(bs: int) -> List[torch.Tensor]:
        outs: List[torch.Tensor] = []
        with torch.inference_mode():
            for st in range(0, len(clip_list), bs):
                batch_pv = torch.stack(clip_list[st : st + bs], dim=0).to(device=device, dtype=dtype, non_blocking=True)
                z_b = model.encoder(pixel_values_videos=batch_pv).last_hidden_state.cpu()
                outs.extend(list(z_b.unbind(dim=0)))
                del batch_pv, z_b
        return outs

    # Step 1: Encode D+1 causal windows with OOM half-batch backoff
    cur_bs = batch_sz
    while True:
        try:
            z_all_cpu = _encode_all(cur_bs)
            break
        except Exception as exc:
            if "OutOfMemoryError" in type(exc).__name__ and cur_bs > 1:
                cur_bs = max(1, cur_bs // 2)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            raise

    # Step 2: Causal world-model rollout with consistent whole-clip fallback on non-OOM predictor drift
    def _run_predictor_rollout(bs: int) -> None:
        with torch.inference_mode():
            for st in range(0, duration_sec, bs):
                en = min(duration_sec, st + bs)
                b_now = en - st
                z_ctx = torch.stack(z_all_cpu[st:en], dim=0).to(device=device, dtype=dtype, non_blocking=True)
                z_true = torch.stack([z_all_cpu[k + 1][-n_tgt:] for k in range(st, en)], dim=0).to(device=device, dtype=dtype, non_blocking=True)
                ctx_m = [torch.arange(0, n_win, device=device, dtype=torch.long).unsqueeze(0).expand(b_now, -1)]
                tgt_m = [torch.arange(n_win, n_win + n_tgt, device=device, dtype=torch.long).unsqueeze(0).expand(b_now, -1)]
                z_pred = model.predictor(z_ctx, context_mask=ctx_m, target_mask=tgt_m).last_hidden_state
                pred_n = F.layer_norm(z_pred.float(), (z_pred.size(-1),))
                true_n = F.layer_norm(z_true.float(), (z_true.size(-1),))
                l1_b = (pred_n - true_n).abs().mean(dim=(1, 2)).cpu().numpy()
                l2_b = torch.linalg.vector_norm(pred_n - true_n, dim=-1).mean(dim=1).cpu().numpy()
                cos_b = (1.0 - F.cosine_similarity(pred_n, true_n, dim=-1)).mean(dim=1).cpu().numpy()
                surprise_l1[st:en] = l1_b
                surprise_l2[st:en] = l2_b
                surprise_cos[st:en] = cos_b
                del z_ctx, z_true, z_pred, pred_n, true_n

    cur_bs = batch_sz
    while True:
        try:
            _run_predictor_rollout(cur_bs)
            break
        except Exception as exc:
            if "OutOfMemoryError" in type(exc).__name__ and cur_bs > 1:
                cur_bs = max(1, cur_bs // 2)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            # Consistent whole-clip causal encoder-cosine fallback so scales NEVER mix mid-clip.
            mode_used = f"vjepa2_encoder_cosine_fallback ({type(exc).__name__}: {str(exc)[:80]})"
            pooled = [F.normalize(z[-n_tgt:].float().mean(dim=0), p=2, dim=-1) for z in z_all_cpu]
            for s in range(duration_sec):
                val = float((1.0 - torch.dot(pooled[s + 1], pooled[s])).item()) if s > 0 else 0.0
                val = max(0.0, val)
                surprise_cos[s] = val
                surprise_l1[s] = val
                surprise_l2[s] = val
            break

    signal_to_spam = np.clip(surprise_cos / (pixel_chaos + eps), 0.0, 20.0)
    del model, processor, pv_all, padded, clip_list, z_all_cpu
    unload_gpu_model()

    return {
        "mode": mode_used,
        "duration_sec": duration_sec,
        "src_fps": src_fps,
        "pixel_chaos": [round(float(x), 4) for x in np.nan_to_num(pixel_chaos, nan=0.0)],
        "semantic_surprise": [round(float(x), 4) for x in np.nan_to_num(surprise_cos, nan=0.0)],
        "semantic_surprise_l1": [round(float(x), 4) for x in np.nan_to_num(surprise_l1, nan=0.0)],
        "semantic_surprise_l2": [round(float(x), 4) for x in np.nan_to_num(surprise_l2, nan=0.0)],
        "signal_to_spam_ratio": [round(float(x), 4) for x in np.nan_to_num(signal_to_spam, nan=0.0)],
    }


def load_unisal_patched(unisal_repo_dir: str = "/content/unisal", device: str = "cuda"):
    """Loads rdroste/unisal (Apache-2.0) cleanly on Python 3.11-3.13 + PyTorch 2.6+ + NumPy 2.x."""
    import torch

    repo = Path(unisal_repo_dir)
    if not repo.exists():
        raise FileNotFoundError(f"UNISAL repo not found at {repo}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from unisal.model import UNISAL  # type: ignore[import-not-found]

    ckpt_dir = repo / "training_runs" / "pretrained_unisal"
    cfg_path = ckpt_dir / "model_cfg.json"
    weights_path = ckpt_dir / "weights_best.pth"

    model_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    cnn_cfg = dict(model_cfg.get("cnn_cfg", {}))
    cnn_cfg["pretrained"] = False
    model_cfg["cnn_cfg"] = cnn_cfg

    model = UNISAL(**model_cfg)
    state = torch.load(str(weights_path), map_location=device, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return model


def _load_opencv_face_cascade():
    """Zero-dependency offline face detector (replaces mediapipe to avoid numpy<2 conflict)."""
    try:
        import cv2

        cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        clf = cv2.CascadeClassifier(cascade_path)
        return clf if not clf.empty() else None
    except Exception:
        return None


def _spectral_residual_fallback_map(
    frame_bgr: np.ndarray,
    prev_gray: Optional[np.ndarray],
    face_cascade: Any = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Commercial-safe fallback: Pure NumPy 2D FFT Spectral Residual + Motion + OpenCV Haar Face Lock."""
    import cv2

    h, w = frame_bgr.shape[:2]
    sh, sw = 96, max(54, int(round(96 * w / max(1, h))))
    small_gray_u8 = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (sw, sh))
    small_gray = small_gray_u8.astype(np.float32)

    fft = np.fft.fft2(small_gray)
    log_amp = np.log(np.abs(fft) + 1e-8)
    phase = np.angle(fft)
    avg_log = cv2.blur(log_amp, (3, 3))
    residual = log_amp - avg_log
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    sal = cv2.GaussianBlur(sal.astype(np.float32), (9, 9), 2.5)
    sal = sal / (float(sal.max()) + 1e-8)

    if prev_gray is not None and prev_gray.shape == small_gray.shape:
        motion = np.abs(small_gray - prev_gray)
        motion = cv2.GaussianBlur(motion, (9, 9), 2.5)
        motion = motion / (float(motion.max()) + 1e-8)
        sal = 0.55 * sal + 0.45 * motion

    if face_cascade is not None:
        try:
            faces = face_cascade.detectMultiScale(small_gray_u8, scaleFactor=1.15, minNeighbors=4, minSize=(10, 10))
            if len(faces) > 0:
                yy, xx = np.mgrid[0:sh, 0:sw]
                face_map = np.zeros((sh, sw), dtype=np.float32)
                for fx, fy, fw, fh in faces:
                    cx = fx + fw * 0.5
                    cy = fy + fh * 0.42
                    sx = max(2.0, fw * 0.45)
                    sy = max(2.0, fh * 0.45)
                    face_map = np.maximum(
                        face_map,
                        np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)),
                    )
                sal = 0.50 * sal + 0.50 * face_map
        except Exception:
            pass

    sal = np.nan_to_num(sal, nan=0.0, posinf=1.0, neginf=0.0)
    return cv2.resize(sal, (w, h), interpolation=cv2.INTER_LINEAR), small_gray


def run_visual_saliency_stage(
    video_path: str,
    platform: str = "UNIVERSAL",
    device: str = "cuda",
    sample_fps: int = 10,
    unisal_repo_dir: str = "/content/unisal",
    chunk_frames: int = 16,
    grid_w: int = 36,
    grid_h: int = 64,
) -> Dict[str, Any]:
    """Runs letterbox-undistorted UNISAL (Apache-2.0) with FFT/Motion/Haar runtime fallback.

    Decodes the first frame before constructing UI masks (immune to rotated metadata bugs)
    and letterbox-pads into (224, 384) with ImageNet mean fill then unpad-crops back to (w, h).
    """
    import cv2
    import torch

    src_fps, duration_sec, _ = _safe_video_timing(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    ret_first, first_frame = cap.read()
    if not ret_first or first_frame is None:
        cap.release()
        raise RuntimeError(f"Video contains no decodable frames: {video_path}")
    # CRITICAL: derive (h, w) from actual decoded pixels, never pre-read CAP_PROP_FRAME_*
    h, w = first_frame.shape[:2]

    eff_platform = (
        "LANDSCAPE_16X9"
        if (w > h and platform.upper() in ("UNIVERSAL", "TIKTOK", "IG_REELS", "YT_SHORTS"))
        else platform.upper()
    )
    hard_mask, caution_mask = build_two_tier_ui_masks(h, w, platform.upper())

    sample_fps = max(1, min(int(sample_fps), max(1, int(round(src_fps)))))
    step = max(1, int(round(src_fps / sample_fps)))
    eff_sal_fps = src_fps / step

    # Undistorted letterbox geometry for UNISAL DHF1K native (224, 384)
    in_h, in_w = 224, 384
    lb_scale = min(in_w / float(w), in_h / float(h))
    lb_w = max(1, min(in_w, int(round(w * lb_scale))))
    lb_h = max(1, min(in_h, int(round(h * lb_scale))))
    pad_l = (in_w - lb_w) // 2
    pad_t = (in_h - lb_h) // 2
    pad_r = in_w - lb_w - pad_l
    pad_b = in_h - lb_h - pad_t

    def _letterbox_rgb(f_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(f_bgr, cv2.COLOR_BGR2RGB)
        res = cv2.resize(rgb, (lb_w, lb_h), interpolation=cv2.INTER_AREA)
        # ImageNet mean fill (~0 after norm) prevents fake black-bar border saliency!
        return cv2.copyMakeBorder(res, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(124, 116, 104))

    unisal_model = None
    backend = "unisal_apache2"
    fwd_params: set[str] = set()
    try:
        unisal_model = load_unisal_patched(unisal_repo_dir, device=device)
        fwd_params = set(inspect.signature(unisal_model.forward).parameters.keys())
    except Exception as exc:
        backend = f"spectral_motion_haar_fallback ({type(exc).__name__})"

    face_cascade = _load_opencv_face_cascade() if unisal_model is None else None
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)

    buckets: Dict[str, List[List[float]]] = {
        k: [[] for _ in range(duration_sec)]
        for k in ("clarity", "dispersion", "hard_col", "weighted_col", "jump", "cx", "cy")
    }
    packed_frames: List[np.ndarray] = []
    prev_centroid: Optional[Tuple[float, float]] = None
    prev_gray_fb: Optional[np.ndarray] = None
    h0 = None

    def _consume(sal_hw: np.ndarray, orig_idx: int) -> None:
        nonlocal prev_centroid
        sal_clean = np.nan_to_num(sal_hw, nan=0.0, posinf=0.0, neginf=0.0)
        c, d, h_col, w_col, jmp, centroid = compute_saliency_metrics_from_map(
            sal_clean, hard_mask, caution_mask, prev_centroid
        )
        prev_centroid = centroid
        sec = int(orig_idx / src_fps)
        while sec >= len(buckets["clarity"]):
            for arr in buckets.values():
                arr.append([])
        buckets["clarity"][sec].append(c)
        buckets["dispersion"][sec].append(d)
        buckets["hard_col"][sec].append(h_col)
        buckets["weighted_col"][sec].append(w_col)
        buckets["jump"][sec].append(jmp)
        buckets["cx"][sec].append(centroid[0])
        buckets["cy"][sec].append(centroid[1])
        packed_frames.append(sal_clean.astype(np.float32))

    chunk_bgr: List[np.ndarray] = [first_frame]
    chunk_idx: List[int] = [0]
    frame_idx = 1

    with torch.inference_mode():
        while True:
            ret, frame = cap.read()
            if ret:
                if frame_idx % step == 0:
                    chunk_bgr.append(frame)
                    chunk_idx.append(frame_idx)
                frame_idx += 1

            if (len(chunk_bgr) == chunk_frames) or (not ret and chunk_bgr):
                if unisal_model is not None:
                    try:
                        arr = np.stack([_letterbox_rgb(f) for f in chunk_bgr], axis=0)
                        x = torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                        x = (x.unsqueeze(0) - mean) / std

                        kwargs: Dict[str, Any] = {}
                        if "source" in fwd_params:
                            kwargs["source"] = "DHF1K"
                        if "target_size" in fwd_params:
                            kwargs["target_size"] = (in_h, in_w)
                        if "static" in fwd_params:
                            kwargs["static"] = False
                        if "h0" in fwd_params and h0 is not None:
                            kwargs["h0"] = h0
                        if "return_hidden" in fwd_params:
                            kwargs["return_hidden"] = True

                        out = unisal_model(x, **kwargs)
                        if isinstance(out, tuple):
                            preds, h0 = out[0], out[1]
                            if isinstance(h0, torch.Tensor):
                                h0 = h0.detach()
                        else:
                            preds = out

                        if preds.max().item() <= 0.0:
                            preds = torch.exp(preds)
                        if preds.ndim == 5:
                            preds = preds.squeeze(2)
                        preds_np = preds[0].float().cpu().numpy()

                        for sal, orig_idx in zip(preds_np, chunk_idx):
                            sal = np.nan_to_num(sal, nan=0.0, posinf=0.0, neginf=0.0)
                            if sal.shape != (in_h, in_w):
                                sal = cv2.resize(sal, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
                            # Exact unpad-crop before resizing to native (w, h)
                            sal_unpad = sal[pad_t : pad_t + lb_h, pad_l : pad_l + lb_w]
                            sal_native = cv2.resize(sal_unpad, (w, h), interpolation=cv2.INTER_LINEAR)
                            _consume(sal_native, orig_idx)
                    except Exception as exc:
                        backend = f"spectral_motion_haar_runtime_fallback ({type(exc).__name__})"
                        del unisal_model
                        unisal_model = None
                        h0 = None
                        face_cascade = _load_opencv_face_cascade()
                        for f_bgr, orig_idx in zip(chunk_bgr, chunk_idx):
                            sal, prev_gray_fb = _spectral_residual_fallback_map(f_bgr, prev_gray_fb, face_cascade)
                            _consume(sal, orig_idx)
                else:
                    for f_bgr, orig_idx in zip(chunk_bgr, chunk_idx):
                        sal, prev_gray_fb = _spectral_residual_fallback_map(f_bgr, prev_gray_fb, face_cascade)
                        _consume(sal, orig_idx)

                chunk_bgr.clear()
                chunk_idx.clear()

            if not ret:
                break

    cap.release()
    saliency_pack = pack_saliency_tensor(packed_frames, saliency_fps=eff_sal_fps, out_w=grid_w, out_h=grid_h)
    del unisal_model, mean, std, h0, packed_frames
    unload_gpu_model()

    def _agg(arr: List[List[float]]) -> List[float]:
        return [round(float(np.mean(b)), 3) if b else 0.0 for b in arr]

    return {
        "backend": backend,
        "platform_mask": eff_platform,
        "clarity_score": _agg(buckets["clarity"]),
        "gaze_dispersion": _agg(buckets["dispersion"]),
        "ui_hard_collision_pct": _agg(buckets["hard_col"]),
        "ui_weighted_penalty_pct": _agg(buckets["weighted_col"]),
        "gaze_jump_velocity": _agg(buckets["jump"]),
        "gaze_centroid_x": _agg(buckets["cx"]),
        "gaze_centroid_y": _agg(buckets["cy"]),
        "saliency_pack": saliency_pack,
    }


def extract_audio_wav(
    video_path: str,
    wav_path: str = "/tmp/audio_16k.wav",
    duration_sec: float = 1.0,
) -> Tuple[str, bool]:
    """Extracts 16kHz mono PCM WAV; synthesizes clean silent WAV if clip is mute/no-audio."""
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-v", "error",
            "-i", video_path, "-map", "0:a:0", "-vn",
            "-ac", "1", "-ar", "16000", "-f", "wav", wav_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and Path(wav_path).exists() and Path(wav_path).stat().st_size > 44:
        return wav_path, True

    n_samples = max(16000, int(math.ceil(max(1.0, duration_sec) * 16000)))
    Path(wav_path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * n_samples)
    return wav_path, False


def _empty_asr_result(duration_sec: int, lang: str = "none") -> Dict[str, Any]:
    return {
        "language": lang,
        "language_probability": 0.0,
        "full_transcript": "",
        "words": [],
        "windows_3s": [""] * max(1, duration_sec),
        "spoken_wpm": [0.0] * max(1, duration_sec),
        "speech_active": [False] * max(1, duration_sec),
    }


def run_asr_stage(
    wav_path: str,
    duration_sec: int,
    device: str = "cuda",
    has_audio: bool = True,
) -> Dict[str, Any]:
    """Stage 1: faster-whisper large-v3-turbo (MIT) with ctranslate2 probe & VAD-empty guard."""
    if not has_audio:
        return _empty_asr_result(duration_sec, lang="none")

    import ctranslate2
    from faster_whisper import WhisperModel

    use_cuda = False
    try:
        use_cuda = device.startswith("cuda") and ctranslate2.get_cuda_device_count() > 0
    except Exception:
        use_cuda = False

    asr_dev = "cuda" if use_cuda else "cpu"
    compute_type = "float16" if use_cuda else "int8"
    asr = None
    for model_name in ("large-v3-turbo", "deepdml/faster-whisper-large-v3-turbo-ct2"):
        try:
            asr = WhisperModel(model_name, device=asr_dev, compute_type=compute_type)
            break
        except Exception:
            if asr_dev == "cuda":
                try:
                    asr = WhisperModel(model_name, device="cpu", compute_type="int8")
                    break
                except Exception:
                    continue
    if asr is None:
        return _empty_asr_result(duration_sec, lang="error")

    words: List[Dict[str, Any]] = []
    full_text_parts: List[str] = []
    lang = "none"
    lang_prob = 0.0
    try:
        segments, info = asr.transcribe(wav_path, beam_size=5, word_timestamps=True, vad_filter=True)
        lang = str(getattr(info, "language", "en") or "en")
        lang_prob = float(getattr(info, "language_probability", 1.0) or 0.0)
        for seg in segments:
            if seg.text and seg.text.strip():
                full_text_parts.append(seg.text.strip())
            if seg.words:
                for w in seg.words:
                    txt = str(w.word).strip()
                    if txt:
                        words.append({"start": round(float(w.start), 3), "end": round(float(w.end), 3), "word": txt})
    except ValueError:
        # Silero VAD strips 100% of pure silence / music-only clips -> ValueError: max() arg is empty
        del asr
        unload_gpu_model()
        return _empty_asr_result(duration_sec, lang="music_or_silent")

    windows_3s: List[str] = []
    spoken_wpm = np.zeros(duration_sec, dtype=np.float32)
    speech_active = np.zeros(duration_sec, dtype=np.bool_)
    for t in range(duration_sec):
        lo, hi = t - 1.5, t + 1.5
        win_words = [w["word"] for w in words if w["end"] >= lo and w["start"] <= hi]
        windows_3s.append(" ".join(win_words).strip())
        sec_words = [w for w in words if w["end"] > t and w["start"] < (t + 1)]
        speech_active[t] = len(sec_words) > 0
        spoken_wpm[t] = len(win_words) * 20.0

    del asr
    unload_gpu_model()
    return {
        "language": lang,
        "language_probability": round(lang_prob, 4),
        "full_transcript": " ".join(full_text_parts).strip(),
        "words": words,
        "windows_3s": windows_3s,
        "spoken_wpm": [round(float(x), 1) for x in spoken_wpm],
        "speech_active": [bool(x) for x in speech_active],
    }


def _unwrap_pooler(out: Any):
    """Immune to transformers 4.x (raw Tensor) vs 5.x (BaseModelOutputWithPooling)."""
    return out.pooler_output if hasattr(out, "pooler_output") else out


def _read_1fps_frames_sequential(video_path: str, duration_sec: int, src_fps: float) -> List[np.ndarray]:
    """Single-pass sequential BGR decoder at t+0.5s (100% VFR-immune and faster than random seeks)."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    target_ids = [max(0, int(round((t + 0.5) * src_fps))) for t in range(duration_sec)]
    sampled: List[np.ndarray] = []
    ptr = 0
    curr_idx = 0
    last_frame: Optional[np.ndarray] = None

    while ptr < len(target_ids):
        ret, frame = cap.read()
        if not ret:
            break
        last_frame = frame
        while ptr < len(target_ids) and target_ids[ptr] <= curr_idx:
            sampled.append(frame)
            ptr += 1
        curr_idx += 1
    cap.release()

    if last_frame is None:
        last_frame = np.zeros((224, 224, 3), dtype=np.uint8)
    while len(sampled) < duration_sec:
        sampled.append(last_frame)
    return sampled[:duration_sec]


def run_siglip2_tension_stage(
    video_path: str,
    windows_3s: List[str],
    device: str = "cuda",
    model_id: Optional[str] = None,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Stage 4: SigLIP 2 (Apache-2.0, non-gated) sequential-decoded 1-fps visual-verbal tension."""
    import cv2
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if (device.startswith("cuda") and torch.cuda.is_available()) else 0.0
    if model_id is None:
        model_id = "google/siglip2-so400m-patch14-384" if vram_gb >= 20.0 else "google/siglip2-base-patch16-224"

    dtype = _get_optimal_torch_dtype(device)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, **get_dtype_kwargs(dtype)).to(device).eval()

    src_fps, _, _ = _safe_video_timing(video_path)
    duration_sec = max(1, len(windows_3s))
    bgr_frames = _read_1fps_frames_sequential(video_path, duration_sec, src_fps)
    pil_frames = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in bgr_frames]

    img_embs, txt_embs = [], []
    with torch.inference_mode():
        for i in range(0, duration_sec, batch_size):
            batch_imgs = pil_frames[i : i + batch_size]
            img_in = processor(images=batch_imgs, return_tensors="pt").to(device)
            img_in = {k: (v.to(dtype=dtype) if v.is_floating_point() else v) for k, v in img_in.items()}
            ie = _unwrap_pooler(model.get_image_features(**img_in)).float()
            img_embs.append(F.normalize(ie, p=2, dim=-1).cpu())

            batch_txts = [(s.lower() if s else "") for s in windows_3s[i : i + batch_size]]
            txt_in = processor(
                text=batch_txts,
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            te = _unwrap_pooler(model.get_text_features(**txt_in)).float()
            txt_embs.append(F.normalize(te, p=2, dim=-1).cpu())

    V = torch.cat(img_embs, dim=0)
    U = torch.cat(txt_embs, dim=0)
    raw_cos = np.nan_to_num((V * U).sum(dim=-1).numpy(), nan=0.0)

    alignment = np.clip((raw_cos - 0.02) / 0.22, 0.0, 1.0)
    tension = 1.0 - alignment
    sweet_spot = 100.0 * np.exp(-0.5 * ((tension - 0.52) / 0.24) ** 2)

    has_speech = [len(s) > 0 for s in windows_3s]
    del model, processor, V, U, bgr_frames, pil_frames
    unload_gpu_model()
    return {
        "model_id": model_id,
        "raw_cosine_similarity": [round(float(x), 4) for x in raw_cos],
        "visual_verbal_tension": [round(float(tension[i]), 4) if has_speech[i] else None for i in range(duration_sec)],
        "tension_sweet_spot_score": [round(float(sweet_spot[i]), 2) if has_speech[i] else None for i in range(duration_sec)],
    }


def run_cpu_pacing_ocr_audio_stage(
    video_path: str,
    wav_path: str,
    duration_sec: int,
    spoken_wpm: List[float],
    speech_active: List[bool],
) -> Dict[str, Any]:
    """Stage 5 (CPU-only, 0 GB VRAM): PySceneDetect v0.6 + RapidOCR v3 + librosa."""
    import cv2
    import librosa
    from scenedetect import AdaptiveDetector, SceneManager, open_video

    # 1) PySceneDetect v0.6 AdaptiveDetector
    cut_timestamps: List[float] = []
    try:
        video = open_video(video_path)
        sm = SceneManager()
        sm.add_detector(AdaptiveDetector(adaptive_threshold=3.0, min_scene_len=10))
        sm.detect_scenes(video)
        scene_list = sm.get_scene_list()
        cut_timestamps = [round(float(s[0].get_seconds()), 3) for s in scene_list[1:]]
    except Exception:
        cut_timestamps = []

    is_cut = np.zeros(duration_sec, dtype=np.bool_)
    for ct in cut_timestamps:
        is_cut[min(duration_sec - 1, max(0, int(ct)))] = True

    cuts_per_5s: List[int] = []
    time_since_cut: List[float] = []
    last_cut_t = 0.0
    for t in range(duration_sec):
        cuts_per_5s.append(sum(1 for ct in cut_timestamps if (t - 4.0) <= ct <= (t + 1.0)))
        recent = [ct for ct in cut_timestamps if ct <= (t + 1.0)]
        if recent:
            last_cut_t = recent[-1]
        time_since_cut.append(round(max(0.0, (t + 0.5) - last_cut_t), 2))

    # 2) RapidOCR v3 (with legacy rapidocr_onnxruntime fallback) via sequential VFR-safe decode
    ocr_engine = None
    ocr_v3 = True
    try:
        from rapidocr import RapidOCR

        ocr_engine = RapidOCR()
    except ImportError:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

            ocr_engine = RapidOCR()
            ocr_v3 = False
        except ImportError:
            ocr_engine = None

    src_fps, _, _ = _safe_video_timing(video_path)
    bgr_frames = _read_1fps_frames_sequential(video_path, duration_sec, src_fps)

    ocr_word_count: List[int] = []
    ocr_new_wpm: List[float] = []
    ocr_coverage_pct: List[float] = []
    ocr_events: List[Dict[str, Any]] = []
    prev_text_blob = ""

    for t, frame in enumerate(bgr_frames):
        fh, fw = frame.shape[:2]
        frame_area = float(max(1, fw * fh))
        txts: List[str] = []
        boxes: List[np.ndarray] = []
        if ocr_engine is not None:
            try:
                if ocr_v3:
                    res = ocr_engine(frame)
                    if res is not None and getattr(res, "txts", None):
                        for txt, box, sc in zip(res.txts, res.boxes, res.scores):
                            if float(sc) >= 0.55 and str(txt).strip():
                                txts.append(str(txt).strip())
                                boxes.append(np.asarray(box, dtype=np.float32))
                else:
                    res, _ = ocr_engine(frame)
                    if res:
                        for box, txt, sc in res:
                            if float(sc) >= 0.55 and str(txt).strip():
                                txts.append(str(txt).strip())
                                boxes.append(np.asarray(box, dtype=np.float32))
            except Exception:
                pass

        blob = " ".join(txts)
        words_now = blob.split()
        ocr_word_count.append(len(words_now))
        sim = SequenceMatcher(None, prev_text_blob.lower(), blob.lower()).ratio() if (prev_text_blob and blob) else 0.0
        new_words = len(words_now) if sim < 0.75 else 0
        ocr_new_wpm.append(float(new_words * 60.0))

        area_sum = sum(float(cv2.contourArea(b.reshape(-1, 1, 2))) for b in boxes) if boxes else 0.0
        ocr_coverage_pct.append(round(min(100.0, (area_sum / frame_area) * 100.0), 2))
        if txts and sim < 0.75:
            ocr_events.append({"t_sec": t, "text": blob, "word_count": len(words_now)})
        prev_text_blob = blob

    ocr_arr = np.array(ocr_new_wpm, dtype=np.float32)
    if duration_sec >= 3:
        ocr_new_arr = np.convolve(ocr_arr, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    else:
        ocr_new_arr = ocr_arr
    total_reading_load_wpm = [round(float(spoken_wpm[t] + ocr_new_arr[t]), 1) for t in range(duration_sec)]

    # 3) librosa RMS loudness, onset strength, pitch variance (zero-padded <2048), dead-air detection
    y, sr = librosa.load(wav_path, sr=16000, mono=True)
    rms_db: List[float] = []
    onset_punch: List[float] = []
    pitch_std_hz: List[float] = []
    is_dead_air: List[bool] = []
    for t in range(duration_sec):
        seg = y[t * sr : (t + 1) * sr]
        if len(seg) < 512:
            rms_db.append(-80.0)
            onset_punch.append(0.0)
            pitch_std_hz.append(0.0)
            is_dead_air.append(True)
            continue
        rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-9)
        db = float(max(-80.0, 20.0 * math.log10(rms)))
        rms_db.append(round(db, 2))
        seg_pad = np.pad(seg, (0, max(0, 2048 - len(seg))))
        onset_punch.append(round(float(np.mean(librosa.onset.onset_strength(y=seg_pad, sr=sr))), 3))

        if speech_active[t]:
            try:
                f0 = librosa.yin(seg_pad, fmin=65, fmax=400, sr=sr, frame_length=2048)
                valid_f0 = f0[(f0 > 70) & (f0 < 390)]
                pitch_std_hz.append(round(float(np.std(valid_f0)) if len(valid_f0) > 2 else 0.0, 2))
            except Exception:
                pitch_std_hz.append(0.0)
        else:
            pitch_std_hz.append(0.0)
        is_dead_air.append(bool(db < -42.0 and not speech_active[t]))

    return {
        "cut_timestamps": cut_timestamps,
        "is_cut": [bool(x) for x in is_cut],
        "cuts_per_5s": cuts_per_5s,
        "time_since_cut_s": time_since_cut,
        "ocr_word_count": ocr_word_count,
        "ocr_screen_coverage_pct": ocr_coverage_pct,
        "total_reading_load_wpm": total_reading_load_wpm,
        "ocr_events": ocr_events,
        "audio_rms_db": rms_db,
        "audio_onset_punch": onset_punch,
        "vocal_pitch_std_hz": pitch_std_hz,
        "is_dead_air": is_dead_air,
    }


def extract_video_signals(
    video_path: str,
    profile: HardwareProfile,
    platform: str = "UNIVERSAL",
    unisal_repo_dir: str = "/content/unisal",
    tmp_wav_path: str = "/tmp/audio_16k.wav",
) -> Dict[str, Any]:
    """Sequential <3.5 GB VRAM orchestrator executing Stages 0-5 and returning unified telemetry."""
    import cv2
    import torch

    device = "cuda" if (profile.tier != "CPU" and torch.cuda.is_available()) else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    media_info = probe_media(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    ok0, f0 = cap.read()
    cap.release()
    if not ok0 or f0 is None:
        raise RuntimeError(f"No decodable video frames found in {video_path}")
    height, width = f0.shape[:2]
    src_fps, duration_sec, _ = _safe_video_timing(video_path)

    # Stage 0: Mute-safe audio demux
    if media_info.get("has_audio", True):
        wav_path, has_audio = extract_audio_wav(video_path, tmp_wav_path, duration_sec=float(duration_sec))
    else:
        wav_path, has_audio = extract_audio_wav(video_path, tmp_wav_path, duration_sec=float(duration_sec))
        has_audio = False

    # Stage 1: ASR + Word Timestamps
    asr = run_asr_stage(wav_path, duration_sec=duration_sec, device=device, has_audio=has_audio)

    # Stage 2: Strictly Causal Zero-Leakage V-JEPA 2 World-Model Surprise (D+1 reused)
    jepa = compute_jepa_surprise_and_chaos(video_path, device=device)

    # Stage 3: Letterbox-undistorted UNISAL Saliency + Viewport UI Masks + Letterboxed 36x64 Pack
    sal_fps = profile.saliency_fps if profile.saliency_fps > 0 else 6
    sal = run_visual_saliency_stage(
        video_path,
        platform=platform,
        device=device,
        sample_fps=sal_fps,
        unisal_repo_dir=unisal_repo_dir,
    )

    # Stage 4: SigLIP 2 Visual-Verbal Tension
    siglip = run_siglip2_tension_stage(video_path, asr["windows_3s"], device=device)

    # Stage 5: CPU Pacing + OCR Reading Load + Audio Prosody
    cpu_sig = run_cpu_pacing_ocr_audio_stage(
        video_path,
        wav_path,
        duration_sec=duration_sec,
        spoken_wpm=asr["spoken_wpm"],
        speech_active=asr["speech_active"],
    )

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    timeline: List[Dict[str, Any]] = []
    for t in range(duration_sec):
        timeline.append(
            {
                "t_sec": t,
                "pixel_chaos": jepa["pixel_chaos"][t] if t < len(jepa["pixel_chaos"]) else 0.0,
                "semantic_surprise": jepa["semantic_surprise"][t] if t < len(jepa["semantic_surprise"]) else 0.0,
                "semantic_surprise_l1": jepa["semantic_surprise_l1"][t] if t < len(jepa["semantic_surprise_l1"]) else 0.0,
                "semantic_surprise_l2": jepa["semantic_surprise_l2"][t] if t < len(jepa["semantic_surprise_l2"]) else 0.0,
                "signal_to_spam_ratio": jepa["signal_to_spam_ratio"][t] if t < len(jepa["signal_to_spam_ratio"]) else 0.0,
                "clarity_score": sal["clarity_score"][t] if t < len(sal["clarity_score"]) else 0.0,
                "gaze_dispersion": sal["gaze_dispersion"][t] if t < len(sal["gaze_dispersion"]) else 0.0,
                "gaze_jump_velocity": sal["gaze_jump_velocity"][t] if t < len(sal["gaze_jump_velocity"]) else 0.0,
                "gaze_centroid_x": sal["gaze_centroid_x"][t] if t < len(sal["gaze_centroid_x"]) else 0.5,
                "gaze_centroid_y": sal["gaze_centroid_y"][t] if t < len(sal["gaze_centroid_y"]) else 0.5,
                "ui_hard_collision_pct": sal["ui_hard_collision_pct"][t] if t < len(sal["ui_hard_collision_pct"]) else 0.0,
                "ui_weighted_penalty_pct": sal["ui_weighted_penalty_pct"][t] if t < len(sal["ui_weighted_penalty_pct"]) else 0.0,
                "raw_vlm_cosine": siglip["raw_cosine_similarity"][t] if t < len(siglip["raw_cosine_similarity"]) else 0.0,
                "visual_verbal_tension": siglip["visual_verbal_tension"][t] if t < len(siglip["visual_verbal_tension"]) else None,
                "tension_sweet_spot_score": siglip["tension_sweet_spot_score"][t] if t < len(siglip["tension_sweet_spot_score"]) else None,
                "is_cut": cpu_sig["is_cut"][t],
                "cuts_per_5s": cpu_sig["cuts_per_5s"][t],
                "time_since_cut_s": cpu_sig["time_since_cut_s"][t],
                "spoken_wpm": asr["spoken_wpm"][t],
                "speech_active": asr["speech_active"][t],
                "ocr_word_count": cpu_sig["ocr_word_count"][t],
                "ocr_screen_coverage_pct": cpu_sig["ocr_screen_coverage_pct"][t],
                "total_reading_load_wpm": cpu_sig["total_reading_load_wpm"][t],
                "audio_rms_db": cpu_sig["audio_rms_db"][t],
                "audio_onset_punch": cpu_sig["audio_onset_punch"][t],
                "vocal_pitch_std_hz": cpu_sig["vocal_pitch_std_hz"][t],
                "is_dead_air": cpu_sig["is_dead_air"][t],
                "transcript_window_3s": asr["windows_3s"][t],
            }
        )

    hook_n = min(3, duration_sec)
    valid_sweet = [x for x in siglip["tension_sweet_spot_score"] if x is not None]
    valid_pitch = [p for p, act in zip(cpu_sig["vocal_pitch_std_hz"], asr["speech_active"]) if act]
    dead_air_sec = int(sum(1 for x in cpu_sig["is_dead_air"] if x))
    total_cuts = len(cpu_sig["cut_timestamps"])
    has_speech = bool(len(asr["words"]) >= 2)

    summary_kpis = {
        "has_audio": bool(has_audio),
        "has_speech": has_speech,
        "hook_3s_jepa_surprise_mean": round(float(np.mean(jepa["semantic_surprise"][:hook_n])), 4),
        "hook_3s_signal_to_spam_mean": round(float(np.mean(jepa["signal_to_spam_ratio"][:hook_n])), 4),
        "overall_signal_to_spam_mean": round(float(np.mean(jepa["signal_to_spam_ratio"])), 4),
        "hook_3s_clarity_mean": round(float(np.mean(sal["clarity_score"][:hook_n])), 2),
        "overall_clarity_mean": round(float(np.mean(sal["clarity_score"])), 2),
        "overall_gaze_dispersion_mean": round(float(np.mean(sal["gaze_dispersion"])), 4),
        "hook_3s_ui_hard_collision_max_pct": round(float(np.max(sal["ui_hard_collision_pct"][:hook_n])), 2),
        "overall_ui_hard_collision_mean_pct": round(float(np.mean(sal["ui_hard_collision_pct"])), 2),
        "overall_ui_weighted_penalty_mean_pct": round(float(np.mean(sal["ui_weighted_penalty_pct"])), 2),
        "overall_tension_sweet_spot_mean": round(float(np.mean(valid_sweet)) if valid_sweet else 50.0, 2),
        "total_cuts": total_cuts,
        "cuts_per_10s": round((total_cuts / max(1.0, duration_sec)) * 10.0, 2),
        "avg_shot_length_sec": round(duration_sec / max(1, total_cuts + 1), 2),
        "dead_air_seconds": dead_air_sec,
        "dead_air_ratio": round(dead_air_sec / max(1, duration_sec), 4),
        "peak_reading_load_wpm": round(float(np.max(cpu_sig["total_reading_load_wpm"])), 1),
        "mean_spoken_wpm": round(float(np.mean(asr["spoken_wpm"])), 1),
        "vocal_pitch_std_mean": round(float(np.mean(valid_pitch)) if valid_pitch else 0.0, 2),
        "language": asr["language"],
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "video_metadata": {
            "filename": Path(video_path).name,
            "duration_sec": duration_sec,
            "src_fps": round(src_fps, 3),
            "width": width,
            "height": height,
            "aspect_ratio": f"{width}:{height}",
            "platform_mask": sal["platform_mask"],
            "has_audio": bool(has_audio),
        },
        "hardware_profile": {
            "tier": profile.tier,
            "gpu_name": profile.gpu_name,
            "vram_gb": profile.vram_gb,
            "dtype": profile.vision_dtype,
            "peak_vram_observed_gb": peak_vram_gb,
        },
        "model_manifest": {
            "asr": {"id": "faster-whisper/large-v3-turbo", "license": "MIT"},
            "world_model": {"id": "facebook/vjepa2-vitl-fpc64-256", "mode": jepa["mode"], "license": "MIT"},
            "saliency": {"id": "rdroste/unisal", "backend": sal["backend"], "license": "Apache-2.0"},
            "vlm_tension": {"id": siglip["model_id"], "license": "Apache-2.0"},
            "ocr": {"id": "rapidocr+onnxruntime", "license": "Apache-2.0"},
            "cuts": {"id": "scenedetect/AdaptiveDetector", "license": "BSD-3-Clause"},
        },
        "summary_kpis": summary_kpis,
        "events": {
            "cut_timestamps": cpu_sig["cut_timestamps"],
            "transcript_full": asr["full_transcript"],
            "transcript_words": asr["words"],
            "ocr_events": cpu_sig["ocr_events"],
        },
        "timeline": timeline,
        "saliency_pack": sal["saliency_pack"],
    }
