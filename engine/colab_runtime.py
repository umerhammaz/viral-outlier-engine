"""Google Colab Pro runtime orchestration, hardware auto-scaling, and 2026 safe zones.

Zero heavy ML imports at module import time so pure-Python checks and HTML builds run
cleanly anywhere while GPU workloads execute seamlessly on Colab T4/L4/A100/H100.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

SCHEMA_VERSION = "v2.2"

# Verified 2025-2026 9:16 UI safe-zone coordinates on a 1080x1920 vertical canvas.
# Tier 1 ("hard_masks_px"): persistent UI chrome & interactive buttons (weight 1.0).
# Tier 2 ("caution_masks_px"): expandable captions, related chips, Shop/CTAs (weight 0.35).
SAFE_ZONES_2026: Dict[str, Any] = {
    "canvas": [1080, 1920],
    "universal_safe_rect_px": [120, 300, 888, 1248],
    "universal_safe_rect_norm": [0.1111, 0.1563, 0.8222, 0.6500],
    "hard_weight": 1.0,
    "caution_weight": 0.35,
    "platforms": {
        "UNIVERSAL": {
            "label": "Universal (TT + IG + YT)",
            "safe_rect_px": [120, 300, 888, 1248],
            "safe_rect_norm": [0.1111, 0.1563, 0.8222, 0.6500],
            "hard_masks_px": [
                {"id": "top_nav", "rect": [0, 0, 1080, 300], "norm": [0.0, 0.0, 1.0, 0.1563], "label": "Top Header / Search / Tabs"},
                {"id": "right_rail", "rect": [888, 840, 1080, 1800], "norm": [0.8222, 0.4375, 1.0, 0.9375], "label": "Right Action Rail"},
                {"id": "bottom_bar", "rect": [0, 1440, 1080, 1920], "norm": [0.0, 0.75, 1.0, 1.0], "label": "Handle / Caption / Audio"},
            ],
            "caution_masks_px": [
                {"id": "caption_exp", "rect": [0, 1248, 888, 1440], "norm": [0.0, 0.65, 0.8222, 0.75], "label": "Expanded Captions / CTA"},
            ],
        },
        "TIKTOK": {
            "label": "TikTok",
            "safe_rect_px": [120, 240, 900, 1260],
            "safe_rect_norm": [0.1111, 0.1250, 0.8333, 0.6563],
            "hard_masks_px": [
                {"id": "top_nav", "rect": [0, 0, 1080, 240], "norm": [0.0, 0.0, 1.0, 0.1250], "label": "Tabs / Search"},
                {"id": "right_rail", "rect": [900, 840, 1080, 1580], "norm": [0.8333, 0.4375, 1.0, 0.8229], "label": "Avatar / Like / Comment / Save / Share"},
                {"id": "bottom_bar", "rect": [0, 1480, 1080, 1920], "norm": [0.0, 0.7708, 1.0, 1.0], "label": "Handle / Caption / Sound / Nav"},
            ],
            "caution_masks_px": [
                {"id": "caption_exp", "rect": [0, 1260, 900, 1480], "norm": [0.0, 0.6563, 0.8333, 0.7708], "label": "Multi-line Caption / Anchor / Shop"},
            ],
        },
        "IG_REELS": {
            "label": "Instagram Reels",
            "safe_rect_px": [65, 269, 960, 1248],
            "safe_rect_norm": [0.0602, 0.1401, 0.8889, 0.6500],
            "hard_masks_px": [
                {"id": "top_header", "rect": [0, 0, 1080, 269], "norm": [0.0, 0.0, 1.0, 0.1401], "label": "Reels Header / Camera"},
                {"id": "right_rail", "rect": [960, 1020, 1080, 1800], "norm": [0.8889, 0.5313, 1.0, 0.9375], "label": "Like / Comment / Share / Remix / Audio"},
                {"id": "bottom_bar", "rect": [0, 1440, 1080, 1920], "norm": [0.0, 0.75, 1.0, 1.0], "label": "Handle / Follow / Caption / Audio"},
            ],
            "caution_masks_px": [
                {"id": "caption_exp", "rect": [0, 1248, 960, 1440], "norm": [0.0, 0.65, 0.8889, 0.75], "label": "Meta 35% Expanded Caption / CTA"},
            ],
        },
        "YT_SHORTS": {
            "label": "YouTube Shorts",
            "safe_rect_px": [48, 300, 888, 1248],
            "safe_rect_norm": [0.0444, 0.1563, 0.8222, 0.6500],
            "hard_masks_px": [
                {"id": "top_header", "rect": [0, 0, 1080, 300], "norm": [0.0, 0.0, 1.0, 0.1563], "label": "Status / Search / Menu"},
                {"id": "right_rail", "rect": [888, 840, 1080, 1780], "norm": [0.8222, 0.4375, 1.0, 0.9271], "label": "Like / Dislike / Comment / Share / Remix"},
                {"id": "bottom_bar", "rect": [0, 1530, 1080, 1920], "norm": [0.0, 0.7969, 1.0, 1.0], "label": "Channel / Subscribe / Title / Sound"},
            ],
            "caution_masks_px": [
                {"id": "title_exp", "rect": [0, 1248, 888, 1530], "norm": [0.0, 0.65, 0.8222, 0.7969], "label": "Related Video Chip / Ad CTA / 3-Line Title"},
            ],
        },
    },
}


@dataclass(frozen=True)
class HardwareProfile:
    """Auto-detected Colab Pro compute tier and precision settings."""

    tier: str  # "CPU" | "T4" | "L4" | "A100_40" | "A100_80" | "H100_G4"
    gpu_name: str
    vram_gb: float
    bf16_supported: bool
    vlm_quant: str  # "none" | "nf4" | "bf16"
    vision_dtype: str  # "float32" | "float16" | "bfloat16"
    saliency_fps: int  # 0 | 6 | 10 | 12
    batch_size: int
    ffmpeg_vcodec: str  # "h264_nvenc" | "libx264"
    ffmpeg_preset_args: tuple[str, ...]


def _parse_ratio(rate_str: Any) -> float:
    try:
        s = str(rate_str or "0").strip()
        if "/" in s:
            num, den = s.split("/", 1)
            d = float(den)
            return float(num) / d if d > 0 else 0.0
        return float(s)
    except Exception:
        return 0.0


def _probe_nvenc() -> bool:
    """Live 1-frame encode test; A100/H100 lack physical NVENC hardware."""
    if shutil.which("ffmpeg") is None:
        return False
    try:
        res = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=0.1",
                "-frames:v",
                "1",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def detect_colab_profile() -> HardwareProfile:
    """Inspects live CUDA device properties + FFmpeg NVENC linkage."""
    try:
        import torch
    except ImportError:
        return HardwareProfile(
            "CPU",
            "None (torch not installed)",
            0.0,
            False,
            "none",
            "float32",
            0,
            1,
            "libx264",
            ("-preset", "veryfast", "-crf", "26"),
        )

    if not torch.cuda.is_available():
        return HardwareProfile(
            "CPU",
            "None",
            0.0,
            False,
            "none",
            "float32",
            0,
            1,
            "libx264",
            ("-preset", "veryfast", "-crf", "26"),
        )

    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024 ** 3), 1)
    major, _ = torch.cuda.get_device_capability(0)
    bf16 = bool(major >= 8 and torch.cuda.is_bf16_supported())
    has_nvenc = _probe_nvenc()

    vcodec = "h264_nvenc" if has_nvenc else "libx264"
    preset = (
        ("-preset", "p4", "-cq", "27", "-rc", "vbr")
        if has_nvenc
        else ("-preset", "veryfast", "-crf", "26")
    )

    if vram_gb >= 70.0:
        tier = "H100_G4" if ("H100" in name or "6000" in name or "G4" in name) else "A100_80"
        return HardwareProfile(tier, name, vram_gb, bf16, "bf16", "bfloat16", 12, 64, vcodec, preset)
    if vram_gb >= 36.0:
        return HardwareProfile("A100_40", name, vram_gb, bf16, "bf16", "bfloat16", 12, 32, vcodec, preset)
    if vram_gb >= 20.0:
        return HardwareProfile("L4", name, vram_gb, bf16, "bf16", "bfloat16", 10, 16, vcodec, preset)
    # T4 (16 GB, Turing SM 7.5): lacks native BF16 tensor cores -> strictly NF4 + FP16.
    return HardwareProfile("T4", name, vram_gb, False, "nf4", "float16", 6, 8, vcodec, preset)


def get_dtype_kwargs(dtype: Any) -> Dict[str, Any]:
    """transformers>=4.56 deprecated torch_dtype in favor of dtype."""
    try:
        import transformers
        from packaging.version import Version

        if Version(transformers.__version__) >= Version("4.56.0"):
            return {"dtype": dtype}
    except Exception:
        pass
    return {"torch_dtype": dtype}


def unload_gpu_model(*objs: Any) -> None:
    """Deterministic VRAM boundary teardown. Callers should `del` their own bindings first."""
    del objs
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def compute_video_fingerprint(path: Path) -> str:
    """Fast FUSE-friendly SHA-256 fingerprint (size + first/mid/last 1 MB) -> 16-hex."""
    p = Path(path)
    size = p.stat().st_size
    if size == 0:
        raise ValueError(f"Empty 0-byte video file: {p}")
    chunk = 1024 * 1024
    h = hashlib.sha256()
    h.update(str(size).encode("utf-8"))
    with open(p, "rb") as f:
        h.update(f.read(chunk))
        if size > chunk * 2:
            f.seek(max(0, (size // 2) - (chunk // 2)))
            h.update(f.read(chunk))
        if size > chunk:
            f.seek(max(0, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


def ensure_drive_layout(drive_root: Path) -> Dict[str, Path]:
    """Creates the canonical /MyDrive/NeuroLab directory tree if missing."""
    root = Path(drive_root)
    paths = {
        "root": root,
        "inbox": root / "inbox",
        "pairs": root / "pairs",
        "concepts": root / "concepts",
        "cache_telemetry": root / "cache" / "telemetry",
        "outcomes": root / "outcomes",
        "models": root / "models",
        "snapshots": root / "models" / "snapshots",
        "thumbnails": root / "thumbnails",
        "thumbnails_competitors": root / "thumbnails" / "competitors",
        "logs": root / "logs",
        "reports": root / "reports",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def atomic_copy_to_drive(local_src: Path, drive_dst: Path, retries: int = 3) -> int:
    """Atomic temp-file write + fsync + replace + byte-size verification with FUSE retry."""
    src = Path(local_src)
    dst = Path(drive_dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
    expected_size = src.stat().st_size
    last_exc: Exception | None = None

    for attempt in range(max(1, retries)):
        try:
            with open(src, "rb") as fsrc, open(tmp_dst, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst, length=4 * 1024 * 1024)
                fdst.flush()
                os.fsync(fdst.fileno())
            os.replace(tmp_dst, dst)
            actual_size = dst.stat().st_size
            if actual_size != expected_size or actual_size == 0:
                raise IOError(f"Drive write verification failed for {dst}: {actual_size} != {expected_size}")
            return actual_size
        except OSError as exc:
            last_exc = exc
            try:
                if tmp_dst.exists():
                    tmp_dst.unlink()
            except OSError:
                pass
            if attempt < retries - 1:
                time.sleep(2 ** attempt)  # 1s, 2s backoff
    assert last_exc is not None
    raise last_exc


def safe_shutdown_colab(
    expected_drive_files: Sequence[Path],
    auto_unassign: bool = True,
    force_unassign_on_flush_fail: bool = False,
) -> None:
    """Verifies output artifacts on Drive, flushes FUSE cleanly, then unassigns VM."""
    for p in expected_drive_files:
        path = Path(p)
        if not path.exists() or path.stat().st_size == 0:
            if not force_unassign_on_flush_fail:
                raise RuntimeError(f"ABORTING UNASSIGN: expected artifact missing or empty: {path}")
    if hasattr(os, "sync"):
        os.sync()
    if not auto_unassign:
        print("AUTO_UNASSIGN disabled — keeping runtime alive. Disconnect manually when done.")
        return
    try:
        from google.colab import drive, runtime  # type: ignore[import-not-found]
    except ImportError:
        print("Not running inside Google Colab — skipping runtime.unassign().")
        return

    flushed = False
    for attempt in range(1, 4):
        try:
            drive.flush_and_unmount()
            flushed = True
            break
        except ValueError as exc:
            if "not mounted" in str(exc).lower():
                flushed = True
                break
            time.sleep(3 * attempt)
        except Exception as exc:
            print(f"[WARN] flush_and_unmount attempt {attempt} failed: {exc}")
            time.sleep(5 * attempt)

    if not flushed and not force_unassign_on_flush_fail:
        raise RuntimeError("Drive flush failed after 3 retries — holding VM so outputs aren't lost!")
    time.sleep(3)
    runtime.unassign()


def probe_media(video_path: str | Path) -> Dict[str, Any]:
    """Inspects container/streams via ffprobe JSON (with OpenCV fallback if ffprobe unavailable)."""
    p = Path(video_path)
    if shutil.which("ffprobe") is not None:
        try:
            res = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_format", "-show_streams",
                    "-of", "json", str(p),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                data = json.loads(res.stdout)
                streams = data.get("streams") or []
                fmt = data.get("format") or {}
                v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
                has_audio = any(s.get("codec_type") == "audio" for s in streams)
                if v_stream is not None:
                    rotation = 0
                    tags = v_stream.get("tags") or {}
                    if "rotate" in tags:
                        try:
                            rotation = int(round(float(tags["rotate"]))) % 360
                        except Exception:
                            rotation = 0
                    for sd in v_stream.get("side_data_list") or []:
                        if "rotation" in sd:
                            try:
                                rotation = int(round(float(sd["rotation"]))) % 360
                            except Exception:
                                pass
                    avg_fps = _parse_ratio(v_stream.get("avg_frame_rate"))
                    r_fps = _parse_ratio(v_stream.get("r_frame_rate"))
                    try:
                        dur = float(v_stream.get("duration") or fmt.get("duration") or 0.0)
                    except Exception:
                        dur = 0.0
                    try:
                        nb_frames = int(v_stream.get("nb_frames") or 0)
                    except Exception:
                        nb_frames = 0
                    if dur <= 0 and nb_frames > 0 and avg_fps > 0:
                        dur = nb_frames / avg_fps
                    return {
                        "has_audio": bool(has_audio),
                        "duration_sec": max(0.0, dur),
                        "width": int(v_stream.get("width") or 0),
                        "height": int(v_stream.get("height") or 0),
                        "rotation": int(rotation),
                        "avg_fps": round(avg_fps, 4),
                        "r_fps": round(r_fps, 4),
                        "pix_fmt": str(v_stream.get("pix_fmt") or ""),
                        "codec_name": str(v_stream.get("codec_name") or ""),
                        "nb_frames": nb_frames,
                    }
        except Exception:
            pass

    # Fallback: OpenCV metadata probe
    try:
        import cv2

        cap = cv2.VideoCapture(str(p))
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cap.release()
            return {
                "has_audio": True,  # Conservative; extract_audio_wav handles mute gracefully
                "duration_sec": (frames / fps) if (frames > 0 and 0 < fps < 240) else 0.0,
                "width": w,
                "height": h,
                "rotation": 0,
                "avg_fps": fps if 0 < fps < 240 else 30.0,
                "r_fps": fps if 0 < fps < 240 else 30.0,
                "pix_fmt": "",
                "codec_name": "",
                "nb_frames": frames,
            }
    except Exception:
        pass
    return {
        "has_audio": True,
        "duration_sec": 0.0,
        "width": 0,
        "height": 0,
        "rotation": 0,
        "avg_fps": 30.0,
        "r_fps": 30.0,
        "pix_fmt": "",
        "codec_name": "",
        "nb_frames": 0,
    }


def prepare_canonical_video(
    src_path: str | Path,
    dst_path: str | Path,
    profile: HardwareProfile,
) -> Tuple[Path, bool]:
    """Stage -1 conditional normalizer: guarantees upright, 8-bit yuv420p, CFR H.264 MP4.

    Passes through untouched (returns (src_path, False)) when input is already clean.
    Handles iPhone HDR 10-bit .mov, rotation tags, VFR drift, WebM/MKV missing frame counts,
    and >1080p clips so every downstream model sees exact aligned frames.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    if shutil.which("ffmpeg") is None:
        return src, False

    info = probe_media(src)
    avg_fps = float(info.get("avg_fps") or 0.0)
    r_fps = float(info.get("r_fps") or 0.0)
    is_vfr = (
        avg_fps <= 0.0
        or avg_fps > 120.0
        or (r_fps > 0.0 and abs(r_fps - avg_fps) / max(1.0, avg_fps) > 0.02)
    )
    is_10bit_or_weird = info.get("pix_fmt") not in ("yuv420p", "")
    is_rotated = int(info.get("rotation") or 0) != 0
    bad_container = (src.suffix.lower() != ".mp4") or (int(info.get("nb_frames") or 0) <= 0)
    oversized = min(int(info.get("width") or 0), int(info.get("height") or 0)) > 1080

    if not (is_vfr or is_10bit_or_weird or is_rotated or bad_container or oversized):
        return src, False

    dst.parent.mkdir(parents=True, exist_ok=True)
    target_fps = max(1, min(30, int(round(avg_fps if 1.0 <= avg_fps <= 120.0 else 30.0))))
    vf_parts = []
    if oversized:
        # Cap short side to 1080 keeping even dimensions & aspect ratio
        w0, h0 = int(info.get("width") or 1080), int(info.get("height") or 1920)
        if w0 <= h0:
            vf_parts.append("scale=1080:-2:flags=lanczos")
        else:
            vf_parts.append("scale=-2:1080:flags=lanczos")
    vf_parts.append("format=yuv420p")
    vf = ",".join(vf_parts)

    def _run_norm(use_nvenc: bool, audio_mode: str) -> bool:
        v_args = (
            ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "20", "-pix_fmt", "yuv420p"]
            if use_nvenc
            else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p"]
        )
        if audio_mode == "copy":
            a_args = ["-c:a", "copy"]
        elif audio_mode == "aac":
            a_args = ["-c:a", "aac", "-b:a", "128k"]
        else:
            a_args = ["-an"]
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-v", "error",
            "-i", str(src),
            "-map", "0:v:0",
            *(["-map", "0:a:0?"] if audio_mode != "none" else []),
            "-sn", "-dn",
            "-vf", vf,
            "-fps_mode", "cfr",
            "-r", str(target_fps),
            *v_args,
            *a_args,
            "-movflags", "+faststart",
            str(dst),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return res.returncode == 0 and dst.exists() and dst.stat().st_size > 0

    try_nvenc = profile.ffmpeg_vcodec == "h264_nvenc"
    attempts = []
    if try_nvenc:
        attempts.extend([(True, "copy"), (True, "aac")])
    attempts.extend([(False, "copy"), (False, "aac"), (False, "none")])
    for use_nv, a_mode in attempts:
        if _run_norm(use_nv, a_mode):
            return dst, True
    return src, False


def transcode_war_room_proxy(
    src_mp4: Path,
    dst_mp4: Path,
    profile: HardwareProfile,
    maxrate_kbps: int = 600,
) -> Path:
    """Transcodes a compact 360x640 24fps H.264 proxy with 0.5s GOP (-g 12) for instant scrubbing.

    Includes format=yuv420p for 10-bit HDR safety, -map 0:v:0 -map 0:a:0? for mute/QuickTime
    safety, and automatic libx264 / -an retry fallbacks.
    """
    src = Path(src_mp4)
    dst = Path(dst_mp4)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH.")

    vf = (
        "scale=360:640:force_original_aspect_ratio=decrease:flags=lanczos,"
        "pad=360:640:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p,fps=24"
    )
    bufsize = maxrate_kbps * 2

    def _run_proxy(use_nvenc: bool, keep_audio: bool) -> subprocess.CompletedProcess[str]:
        if use_nvenc:
            video_args: List[str] = [
                "-c:v", "h264_nvenc",
                "-profile:v", "main",
                "-pix_fmt", "yuv420p",
                "-preset", "p4",
                "-rc", "vbr",
                "-cq", "27",
                "-maxrate", f"{maxrate_kbps}k",
                "-bufsize", f"{bufsize}k",
                "-g", "12",
                "-no-scenecut", "1",
            ]
        else:
            video_args = [
                "-c:v", "libx264",
                "-profile:v", "main",
                "-level", "3.1",
                "-pix_fmt", "yuv420p",
                "-preset", "veryfast",
                "-crf", "26",
                "-maxrate", f"{maxrate_kbps}k",
                "-bufsize", f"{bufsize}k",
                "-g", "12",
                "-keyint_min", "12",
                "-sc_threshold", "0",
            ]
        audio_args = ["-map", "0:a:0?", "-c:a", "aac", "-b:a", "64k", "-ac", "1"] if keep_audio else ["-an"]
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-v", "error",
            "-i", str(src),
            "-map", "0:v:0",
            "-sn", "-dn",
            "-vf", vf,
            *video_args,
            *audio_args,
            "-movflags", "+faststart",
            str(dst),
        ]
        return subprocess.run(cmd, capture_output=True, text=True, check=False)

    attempts = []
    if profile.ffmpeg_vcodec == "h264_nvenc":
        attempts.extend([(True, True), (True, False)])
    attempts.extend([(False, True), (False, False)])

    last_err = ""
    for use_nv, keep_a in attempts:
        res = _run_proxy(use_nv, keep_a)
        if res.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return dst
        last_err = (res.stderr or "").strip()

    raise RuntimeError(f"FFmpeg proxy transcode failed for {src}: {last_err}")
