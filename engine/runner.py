"""Colab Pro bootstrap + 5-mode Viral Outlier Engine runner (v2.2 + DeepSeek V4.1 API).

This module lives in GitHub so the Colab notebook itself stays a tiny 1-cell launcher
that never hangs the browser UI.
"""

from __future__ import annotations

import csv
import ctypes
import importlib.metadata as md
import importlib.util
import json
import os
import shutil
import site
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_CONFIG: Dict[str, Any] = {
    "MODE": "ANALYZE_INBOX_AB_DUEL",
    "NICHE": "tech & AI creators",
    "TARGET_PLATFORM": "UNIVERSAL",
    "DRIVE_ROOT": "/content/drive/MyDrive/NeuroLab",
    "LLM_BACKEND": "DEEPSEEK_OFFICIAL_API",
    "DEEPSEEK_MODEL": "deepseek-flash",
    "API_BASE_URL": "https://openrouter.ai/api/v1",
    "API_MODEL": "qwen/qwen3-8b",
    "ENABLE_VLM_FRAME_CRITIQUE": True,
    "AUTO_UNASSIGN_ON_FINISH": True,
    "UNASSIGN_ON_ERROR": True,
    "FORCE_RECOMPUTE_CACHE": False,
    "EMBED_THRESHOLD_MB": 28.0,
    "CONCEPTS_CSV": "ideas.csv",
    "GREENLIGHT_FRACTION": 0.15,
    "THUMBNAIL_SURFACE": "AUTO_UNIVERSAL",
    "VIDEO_TITLE": "",
    "VIDEO_PREMISE": "",
    "THUMBNAILS_DIR": "",
    "COMPETITORS_DIR": "",
    "INBOX_DIR": "",
    "PAIRS_DIR": "",
    "CONCEPTS_DIR": "",
    "OUTCOME_CREATOR_ID": "SELF_USER",
    "OUTCOME_WINNER_FILE": "hook_B.mp4",
    "OUTCOME_FLOP_FILE": "hook_A.mp4",
    "OUTCOME_WINNER_VIEWS": 85000,
    "OUTCOME_FLOP_VIEWS": 4200,
    "OUTCOME_NOTES": "Stronger Frame-0 clarity and delayed payoff",
}

GPU_REQUIRED_MODES = ("ANALYZE_INBOX_AB_DUEL", "CALIBRATE_NICHE_PAIRS")


def is_api_backend(llm_backend: str) -> bool:
    """Returns True when using a remote LLM API instead of local Qwen3-8B weights."""
    return str(llm_backend) in ("DEEPSEEK_OFFICIAL_API", "OPENAI_COMPAT_API")


def bootstrap_colab_env(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Mounts Drive, checks GPU gate, installs ABI-safe deps via uv, preloads cuDNN, clones UNISAL."""
    mode = str(cfg["MODE"])
    llm_backend = str(cfg["LLM_BACKEND"])

    # Enable Hugging Face Xet fast ingress BEFORE importing huggingface_hub/transformers
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["HF_HOME"] = "/content/hf_cache"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    work_dir = Path("/content/work")
    work_dir.mkdir(parents=True, exist_ok=True)
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))

    # Mount Google Drive inside Colab
    try:
        from google.colab import drive  # type: ignore[import-not-found]

        if not Path("/content/drive/MyDrive").exists():
            drive.mount("/content/drive", force_remount=False)
    except ImportError:
        print("[INFO] Not running in Colab — using DRIVE_ROOT as local folder.")

    # Smart GPU Gate before installing heavy packages
    has_cuda = False
    gpu_name = "CPU"
    vram_gb = 0.0
    try:
        import torch

        has_cuda = bool(torch.cuda.is_available())
        if has_cuda:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
    except ImportError:
        pass

    print(f"Detected Hardware: {gpu_name} ({vram_gb} GB VRAM)")
    if mode in GPU_REQUIRED_MODES and not has_cuda:
        raise RuntimeError(
            f"MODE={mode} requires a GPU runtime. "
            "Click Runtime → Change runtime type → L4 GPU (recommended) or T4 GPU, then re-run."
        )
    api_mode = is_api_backend(llm_backend)
    if mode == "PRE_SHOOT_CONCEPT_KILLER" and llm_backend == "LOCAL_QWEN3_COLAB" and not has_cuda:
        raise RuntimeError(
            "MODE=PRE_SHOOT_CONCEPT_KILLER with LLM_BACKEND=LOCAL_QWEN3_COLAB requires a GPU runtime "
            "(L4 recommended / T4 works), OR switch LLM_BACKEND='DEEPSEEK_OFFICIAL_API' / 'OPENAI_COMPAT_API' to run on cheap CPU."
        )
    if mode == "THUMBNAIL_AB_DUEL" and llm_backend == "LOCAL_QWEN3_COLAB" and not has_cuda:
        raise RuntimeError(
            "MODE=THUMBNAIL_AB_DUEL with LLM_BACKEND=LOCAL_QWEN3_COLAB requires a GPU runtime, "
            "OR switch LLM_BACKEND='DEEPSEEK_OFFICIAL_API' / 'OPENAI_COMPAT_API' to run on cheap CPU."
        )
    if (mode == "LOG_REAL_OUTCOME" and has_cuda) or (
        mode in ("PRE_SHOOT_CONCEPT_KILLER", "THUMBNAIL_AB_DUEL") and has_cuda and api_mode
    ):
        print(f"[CU TIP] MODE={mode} runs on CPU (~0.07 CU/hr) with API mode — use GPU only if you want UNISAL/SigLIP 2.")

    # Ensure uv is installed (not preinstalled on default Colab images)
    if shutil.which("uv") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)

    # Pin Colab's preinstalled PyTorch + NumPy so uv NEVER breaks CUDA/NumPy ABI
    constraints_path = Path("/tmp/colab_constraints.txt")
    lines: List[str] = []
    for pkg in ("torch", "torchvision", "torchaudio", "numpy"):
        try:
            lines.append(f"{pkg}=={md.version(pkg)}")
        except md.PackageNotFoundError:
            pass
    constraints_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    common_pkgs = [
        "scikit-learn>=1.5",
        "scipy>=1.13",
        "joblib",
        "pandas",
        "pydantic>=2.9",
        "json-repair>=0.35",
        "packaging",
        "openai",
    ]
    scene_pkg = "scenedetect>=0.6.4" if importlib.util.find_spec("cv2") else "scenedetect[opencv]>=0.6.4"
    gpu_pkgs = [
        "huggingface_hub[hf_xet]>=0.32.0",
        "transformers>=4.57.0,<6.0.0",
        "accelerate>=1.2.0",
        "bitsandbytes>=0.46.1",
        "qwen-vl-utils>=0.0.14",
        "faster-whisper>=1.1.0",
        "ctranslate2>=4.5.0",
        scene_pkg,
        "rapidocr",
        "onnxruntime",
        "librosa",
        "soundfile",
    ]

    cpu_thumb_pkgs = ["pillow", "rapidocr", "onnxruntime"] if (mode == "THUMBNAIL_AB_DUEL" and not has_cuda) else []
    install_list = common_pkgs + (gpu_pkgs if (has_cuda or mode in GPU_REQUIRED_MODES) else cpu_thumb_pkgs)
    print(f"Installing {len(install_list)} commercial-safe packages via uv...")
    subprocess.run(
        ["uv", "pip", "install", "--system", "--no-cache", "-q", "-c", str(constraints_path), *install_list],
        check=True,
    )

    # Preload pip-installed cuBLAS/cuDNN shared libs for ctranslate2 on Colab cuDNN 9 / CUDA 13
    if has_cuda:
        try:
            sp_roots = list(site.getsitepackages()) + [site.getusersitepackages()]
            preloaded = 0
            for root in sp_roots:
                for sub in ("nvidia/cublas/lib", "nvidia/cudnn/lib"):
                    lib_dir = Path(root) / sub
                    if not lib_dir.exists():
                        continue
                    for so in sorted(lib_dir.glob("*.so*")):
                        if so.is_file():
                            try:
                                ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                                preloaded += 1
                            except OSError:
                                pass
            if preloaded:
                print(f"  Preloaded {preloaded} NVIDIA CUDA/cuDNN libs for ctranslate2.")
        except Exception as exc:
            print(f"  [WARN] cuBLAS/cuDNN preload skipped: {exc}")

    # Clone Apache-2.0 UNISAL (weights_best.pth lives directly inside the repo)
    if (has_cuda or mode in GPU_REQUIRED_MODES) and not Path("/content/unisal").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "-q", "https://github.com/rdroste/unisal.git", "/content/unisal"],
            check=True,
        )

    print("✅ Bootstrap complete.")
    return {"has_cuda": has_cuda, "gpu_name": gpu_name, "vram_gb": vram_gb, "work_dir": work_dir}


def run_from_colab(
    config: Optional[Dict[str, Any]] = None,
    skip_bootstrap: bool = False,
    defer_shutdown: bool = False,
) -> List[Path]:
    """Full 5-mode Colab runner: bootstrap -> execute selected mode -> atomic Drive verify -> shutdown."""
    cfg: Dict[str, Any] = {**DEFAULT_CONFIG, **(config or {})}
    if skip_bootstrap:
        work_dir = Path("/content/work")
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        boot = bootstrap_colab_env(cfg)
        work_dir = Path(boot["work_dir"])

    # Lazy-import ML/engine dependencies AFTER bootstrap_colab_env finishes installing packages.
    import numpy as np

    from .colab_runtime import (
        SCHEMA_VERSION,
        atomic_copy_to_drive,
        compute_video_fingerprint,
        detect_colab_profile,
        ensure_drive_layout,
        prepare_canonical_video,
        probe_media,
        safe_shutdown_colab,
        transcode_war_room_proxy,
        unload_gpu_model,
    )
    from .cognitive import (
        LocalQwenBackend,
        OpenAICompatibleBackend,
        analyze_curiosity_debt_and_loop,
        caption_boundary_image_pairs,
        caption_boundary_image_pairs_api,
        clear_cognitive_caches,
        compute_concept_hook_surprisals,
        compute_word_surprisal,
        compute_wrap_surprisal_gain,
        generate_surgical_hook_rewrites,
        load_qwen_text_model,
        load_surprisal_base_model,
        run_12_persona_tail_simulator,
        run_preshoot_concept_killer,
    )
    from .ranker import (
        FEATURE_COLS,
        MatchedPairBradleyTerryRanker,
        compute_heuristic_score,
        discover_drive_pairs,
        extract_feature_vector,
        generate_timestamped_fixes,
    )
    from .signals import extract_video_signals
    from .thumbnails import IMAGE_EXTENSIONS, run_thumbnail_ab_duel
    from .war_room_html import build_concepts_html, build_thumbnails_html, build_war_room_html

    mode = str(cfg["MODE"])
    niche = str(cfg["NICHE"])
    target_platform = str(cfg["TARGET_PLATFORM"])
    drive_root = str(cfg["DRIVE_ROOT"])
    llm_backend = str(cfg["LLM_BACKEND"])
    deepseek_model = str(cfg["DEEPSEEK_MODEL"])
    api_base_url = str(cfg["API_BASE_URL"])
    api_model = str(cfg["API_MODEL"])
    enable_vlm = bool(cfg["ENABLE_VLM_FRAME_CRITIQUE"])
    auto_unassign = bool(cfg["AUTO_UNASSIGN_ON_FINISH"])
    unassign_on_error = bool(cfg["UNASSIGN_ON_ERROR"])
    force_recompute = bool(cfg["FORCE_RECOMPUTE_CACHE"])
    embed_threshold_mb = float(cfg["EMBED_THRESHOLD_MB"])
    concepts_csv = str(cfg["CONCEPTS_CSV"])
    greenlight_frac = float(cfg["GREENLIGHT_FRACTION"])
    thumb_surface = str(cfg["THUMBNAIL_SURFACE"])
    video_title = str(cfg["VIDEO_TITLE"])
    video_premise = str(cfg["VIDEO_PREMISE"])
    outcome_creator_id = str(cfg["OUTCOME_CREATOR_ID"])
    outcome_winner_file = str(cfg["OUTCOME_WINNER_FILE"])
    outcome_flop_file = str(cfg["OUTCOME_FLOP_FILE"])
    outcome_winner_views = int(cfg["OUTCOME_WINNER_VIEWS"])
    outcome_flop_views = int(cfg["OUTCOME_FLOP_VIEWS"])
    outcome_notes = str(cfg["OUTCOME_NOTES"])

    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dirs = ensure_drive_layout(Path(drive_root))
    for cfg_k, dir_k in (
        ("THUMBNAILS_DIR", "thumbnails"),
        ("COMPETITORS_DIR", "thumbnails_competitors"),
        ("INBOX_DIR", "inbox"),
        ("PAIRS_DIR", "pairs"),
        ("CONCEPTS_DIR", "concepts"),
    ):
        custom = str(cfg.get(cfg_k) or "").strip()
        if custom:
            p_custom = Path(custom).expanduser()
            p_custom.mkdir(parents=True, exist_ok=True)
            dirs[dir_k] = p_custom
    profile = detect_colab_profile()
    print(f"Hardware Profile: {profile}")

    def _get_api_key(secret_name: str = "DEEPSEEK_API_KEY") -> str:
        candidates = [secret_name]
        if secret_name == "DEEPSEEK_API_KEY":
            candidates.append("OPENAI_COMPAT_API_KEY")
        for name in candidates:
            try:
                from google.colab import userdata  # type: ignore[import-not-found]

                k = userdata.get(name)
                if k:
                    return k
            except Exception:
                pass
            k = os.environ.get(name, "")
            if k:
                return k
        if secret_name == "DEEPSEEK_API_KEY":
            raise RuntimeError(
                "DEEPSEEK_OFFICIAL_API selected but DEEPSEEK_API_KEY was not found in Colab Secrets or env. "
                "Open Colab's 🔑 Secrets sidebar, add DEEPSEEK_API_KEY, and toggle Notebook access ON."
            )
        raise RuntimeError(f"{llm_backend} selected but {secret_name} not found in Colab Secrets or env.")

    def _build_api_llm() -> OpenAICompatibleBackend:
        if llm_backend == "DEEPSEEK_OFFICIAL_API":
            return OpenAICompatibleBackend(
                "https://api.deepseek.com",
                _get_api_key("DEEPSEEK_API_KEY"),
                model=deepseek_model,
            )
        return OpenAICompatibleBackend(
            api_base_url,
            _get_api_key("OPENAI_COMPAT_API_KEY"),
            model=api_model,
        )

    def _maybe_evict_hf_cache(min_free_gb: float = 22.0) -> None:
        """Evicts downloaded HF model blobs ONLY when /content free disk drops below threshold."""
        target = Path("/content") if Path("/content").exists() else work_dir
        try:
            free_gb = shutil.disk_usage(target).free / (1024 ** 3)
        except OSError:
            return
        if free_gb >= min_free_gb:
            return
        hub_dir = Path("/content/hf_cache/hub")
        if not hub_dir.exists():
            return
        print(f"  [DISK] Only {free_gb:.1f} GB free (< {min_free_gb:.1f} GB) — evicting HF model cache...")
        for d in list(hub_dir.glob("models--*")):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)

    def _checkpoint_path(vid_fp: str) -> Path:
        return dirs["cache_telemetry"] / f"{vid_fp}_{SCHEMA_VERSION}.telemetry.json"

    def _save_telemetry_atomic(vid_fp: str, data: dict) -> Path:
        local_cp = work_dir / f"{vid_fp}.telemetry.json"
        local_cp.write_text(json.dumps(data), encoding="utf-8")
        dst = _checkpoint_path(vid_fp)
        try:
            atomic_copy_to_drive(local_cp, dst)
        finally:
            if local_cp.exists():
                local_cp.unlink()
        return dst

    def _load_cached_telemetry(
        vid_fp: str,
        allow_signals_only: bool = False,
        ignore_force_flag: bool = False,
    ) -> Optional[dict]:
        cp = _checkpoint_path(vid_fp)
        if (force_recompute and not ignore_force_flag) or not cp.exists():
            return None
        try:
            data = json.loads(cp.read_text(encoding="utf-8"))
            status = data.get("status")
            if status == "complete" and data.get("cognitive"):
                return data
            if allow_signals_only and status == "signals_only" and data.get("timeline") is not None:
                return data
        except Exception:
            return None
        return None

    def _save_boundary_jpegs(video_path: Path, vid_fp: str) -> Optional[Tuple[str, str]]:
        """Extracts Frame 0 and final usable frame to local NVMe JPEGs for single-load batch VLM captioning."""
        try:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                return None
            ok0, f0 = cap.read()
            if not ok0 or f0 is None:
                cap.release()
                return None
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            f_end = f0
            if n_frames > 2:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n_frames - 2))
                ok1, cand = cap.read()
                if ok1 and cand is not None:
                    f_end = cand
            cap.release()
            p0 = work_dir / f"kf_{vid_fp}_0.jpg"
            p1 = work_dir / f"kf_{vid_fp}_1.jpg"
            cv2.imwrite(str(p0), f0, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            cv2.imwrite(str(p1), f_end, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            return (str(p0), str(p1))
        except Exception as exc:
            print(f"  [WARN] Could not extract boundary JPEGs for {vid_fp}: {exc}")
            return None

    def _extract_signals_with_resume(video_paths: List[Path]) -> List[Tuple[Path, str, dict]]:
        """Phase A: Deduplicate, normalize (Stage -1), extract signals, checkpoint signals_only, and batch VLM."""
        items: List[Tuple[Path, str, dict]] = []
        seen_fps: set[str] = set()
        pending_kf_jobs: List[Tuple[int, str, Tuple[str, str]]] = []
        can_vlm = enable_vlm and (llm_backend == "DEEPSEEK_OFFICIAL_API" or profile.tier != "CPU")

        for vp in video_paths:
            vid_fp = compute_video_fingerprint(vp)
            if vid_fp in seen_fps:
                print(f"  [DEDUP] Skipping duplicate file content {vp.name} ({vid_fp})")
                continue
            seen_fps.add(vid_fp)

            cached = _load_cached_telemetry(vid_fp, allow_signals_only=True)
            if cached is not None:
                st = cached.get("status", "complete")
                print(f"  [CACHE HIT:{st}] {vp.name} ({vid_fp})")
                idx = len(items)
                items.append((vp, vid_fp, cached))
                if st == "signals_only" and can_vlm and not (cached.get("vlm_boundary_captions") or {}).get("frame0"):
                    local_tmp = work_dir / f"kfsrc_{vid_fp}{vp.suffix or '.mp4'}"
                    shutil.copy2(vp, local_tmp)
                    pair_jpg = _save_boundary_jpegs(local_tmp, vid_fp)
                    if local_tmp.exists():
                        local_tmp.unlink()
                    if pair_jpg is not None:
                        pending_kf_jobs.append((idx, vid_fp, pair_jpg))
                continue

            # Copy to local NVMe before ffprobe/ffmpeg/OpenCV seeking (never seek directly on Drive FUSE)
            local_raw = work_dir / f"raw_{vid_fp}{vp.suffix or '.mp4'}"
            local_canon = work_dir / f"canon_{vid_fp}.mp4"
            wav_p = work_dir / f"{vid_fp}.wav"
            shutil.copy2(vp, local_raw)
            try:
                canon_path, was_norm = prepare_canonical_video(local_raw, local_canon, profile)
                if was_norm:
                    print(f"  [NORM] Canonicalized {vp.name} -> upright 8-bit CFR H.264")
                media_info = probe_media(canon_path)
                print(
                    f"  [SIGNALS] Extracting {vp.name} ({vid_fp}, {media_info.get('width', '?')}x{media_info.get('height', '?')})..."
                )
                sig = extract_video_signals(
                    str(canon_path),
                    profile=profile,
                    platform=target_platform,
                    unisal_repo_dir="/content/unisal",
                    tmp_wav_path=str(wav_p),
                )
                sig["video_fingerprint"] = vid_fp
                sig["video_metadata"]["filename"] = vp.name
                sig["video_metadata"]["was_canonicalized"] = bool(was_norm)
                sig["status"] = "signals_only"

                idx = len(items)
                if can_vlm:
                    pair_jpg = _save_boundary_jpegs(canon_path, vid_fp)
                    if pair_jpg is not None:
                        pending_kf_jobs.append((idx, vid_fp, pair_jpg))

                # Immediately commit signals_only checkpoint to Drive before moving to next video
                _save_telemetry_atomic(vid_fp, sig)
                print(f"    ✓ Signals checkpointed: {_checkpoint_path(vid_fp).name}")
                items.append((vp, vid_fp, sig))
            finally:
                for p_tmp in (local_raw, local_canon, wav_p):
                    if p_tmp.exists():
                        p_tmp.unlink()

        # Single-load batch VLM captioning AFTER all signal extraction finishes
        if can_vlm and pending_kf_jobs:
            try:
                jpg_pairs = [jp for _, _, jp in pending_kf_jobs]
                if llm_backend == "DEEPSEEK_OFFICIAL_API":
                    print(
                        f"  [VLM] Native multimodal deepseek-flash captioning {len(pending_kf_jobs)} boundary pair(s) (0 local VLM VRAM)..."
                    )
                    caps = caption_boundary_image_pairs_api(
                        jpg_pairs,
                        "https://api.deepseek.com",
                        _get_api_key("DEEPSEEK_API_KEY"),
                        model="deepseek-flash",
                    )
                else:
                    print(f"  [VLM] Loading Qwen3-VL-8B ONCE for {len(pending_kf_jobs)} boundary keyframe pair(s)...")
                    caps = caption_boundary_image_pairs(jpg_pairs)
                for (idx, vid_fp, _), (c0, c1) in zip(pending_kf_jobs, caps):
                    _, _, sig = items[idx]
                    sig["vlm_boundary_captions"] = {"frame0": c0, "frame_end": c1}
                    _save_telemetry_atomic(vid_fp, sig)
            except Exception as exc:
                print(f"  [WARN] Batch VLM boundary caption skipped: {exc}")
                for idx, vid_fp, _ in pending_kf_jobs:
                    items[idx][2].setdefault("vlm_boundary_captions", {"frame0": "", "frame_end": ""})
            finally:
                for _, _, (p0, p1) in pending_kf_jobs:
                    for p_s in (p0, p1):
                        p_j = Path(p_s)
                        if p_j.exists():
                            p_j.unlink()
                _maybe_evict_hf_cache(22.0)

        return items

    def _enrich_cognitive_with_resume(items: List[Tuple[Path, str, dict]], ranker: Any = None) -> List[dict]:
        """Phase B: Strict sequential Base LM -> unload -> Qwen3-8B (or API w/ Base LM resident) -> Hook Rewrites."""
        pending = [i for i, (_, _, d) in enumerate(items) if d.get("status") != "complete"]
        if pending:
            base_model = base_tok = qwen_model = qwen_tok = llm = None
            precomputed_wraps: Dict[int, Tuple[float, float]] = {}
            try:
                # Stage B1: Load Qwen3-1.7B-Base ALONE -> compute exact word surprisal + wrap PMI
                print("  [COGNITIVE] Loading Qwen/Qwen3-1.7B-Base for exact Shannon surprisal + wrap PMI...")
                base_model, base_tok, _ = load_surprisal_base_model("Qwen/Qwen3-1.7B-Base")

                for i in pending:
                    vp, vid_fp, d = items[i]
                    words = d.get("events", {}).get("transcript_words", [])
                    dur = float(d["video_metadata"]["duration_sec"])
                    surp = compute_word_surprisal(words, dur, base_model, base_tok)
                    d.setdefault("cognitive", {})["surprisal_features"] = surp["features"]
                    d["cognitive"]["surprisal_per_sec"] = surp["surprisal_per_sec"]
                    d["events"]["transcript_words"] = surp["words"]

                    # Precompute symmetric wrap surprisal gain BEFORE unloading Base LM
                    caps = d.get("vlm_boundary_captions") or {}
                    c0, c1 = caps.get("frame0", ""), caps.get("frame_end", "")
                    if dur < 5.0 or not words or len(words) < 2:
                        precomputed_wraps[i] = (0.0, 0.0)
                    else:
                        if dur >= 6.0:
                            head_w = [w for w in words if float(w["start"]) <= 2.5]
                            tail_w = [w for w in words if float(w["end"]) >= dur - 3.5 and float(w["start"]) > 2.5]
                        else:
                            mid = len(words) // 2
                            head_w = words[:mid]
                            tail_w = words[mid:]
                        h_txt = " ".join(str(w.get("word", "")).strip() for w in head_w)
                        t_txt = " ".join(str(w.get("word", "")).strip() for w in tail_w)
                        precomputed_wraps[i] = compute_wrap_surprisal_gain(
                            h_txt,
                            t_txt,
                            base_model,
                            base_tok,
                            frame0_vlm_caption=c0,
                            frame_end_vlm_caption=c1,
                        )

                # Stage B2: Load LLM backend (API keeps Base LM resident for exact hook surprisal; local unloads Base LM first!)
                if is_api_backend(llm_backend):
                    llm = _build_api_llm()
                    print(
                        f"  [COGNITIVE] Using API backend: {llm_backend} ({llm.model}) — keeping Qwen3-1.7B-Base (~3.4 GB) for exact rewrite surprisal!"
                    )
                    rw_model, rw_tok, rw_scorer = base_model, base_tok, "base_lm"
                else:
                    # Strict sequential unload so Base LM + Qwen3-8B NEVER co-reside on T4 or L4
                    clear_cognitive_caches()
                    del base_model, base_tok
                    base_model = base_tok = None
                    unload_gpu_model()
                    _maybe_evict_hf_cache(22.0)

                    print("  [COGNITIVE] Loading Qwen/Qwen3-8B (enable_thinking=False)...")
                    qwen_model, qwen_tok, qinfo = load_qwen_text_model("Qwen/Qwen3-8B")
                    print(f"    Loaded Qwen3-8B | 4-bit={qinfo['quantized_4bit']}")
                    llm = LocalQwenBackend(qwen_model, qwen_tok)
                    rw_model, rw_tok, rw_scorer = qwen_model, qwen_tok, "instruct_fallback"

                for i in pending:
                    vp, vid_fp, d = items[i]
                    words = d.get("events", {}).get("transcript_words", [])
                    dur = float(d["video_metadata"]["duration_sec"])
                    caps = d.get("vlm_boundary_captions") or {}
                    kpis = d.get("summary_kpis") or {}
                    print(f"  [COGNITIVE] Analyzing open loops + 12-persona council + hook rewrites for {vp.name}...")

                    debt_res = analyze_curiosity_debt_and_loop(
                        words,
                        dur,
                        llm,
                        base_model=None,
                        base_tokenizer=None,
                        frame0_vlm_caption=caps.get("frame0", ""),
                        frame_end_vlm_caption=caps.get("frame_end", ""),
                        precomputed_wrap=precomputed_wraps.get(i, (0.0, 0.0)),
                    )
                    council_res = run_12_persona_tail_simulator(
                        words,
                        dur,
                        niche,
                        llm,
                        visual_summary=f"Frame0: {caps.get('frame0', '')} | Cuts/10s: {kpis.get('cuts_per_10s', 0)}",
                    )
                    d["cognitive"]["curiosity_debt"] = debt_res
                    d["cognitive"]["persona_council"] = council_res

                    # Preliminary diagnosis -> AI Surgical 0-3s Hook Rewrites verified by Goldilocks surprisal
                    feats = extract_feature_vector(d)
                    has_speech = kpis.get("has_speech")
                    diag = (
                        ranker.diagnose_draft(feats)
                        if ranker is not None
                        else compute_heuristic_score(feats, has_speech=has_speech)
                    )
                    fixes = generate_timestamped_fixes(d, diag, top_k=3)
                    rewrites = generate_surgical_hook_rewrites(
                        words,
                        diag,
                        fixes,
                        niche,
                        llm,
                        base_model=rw_model,
                        base_tokenizer=rw_tok,
                        scorer_label=rw_scorer,
                    )
                    d["cognitive"]["hook_rewrites"] = rewrites
                    d["status"] = "complete"

                    # Crash-safe atomic checkpoint IMMEDIATELY after each video finishes
                    cp_dst = _save_telemetry_atomic(vid_fp, d)
                    print(f"    ✓ Checkpointed {vp.name} -> {cp_dst.name}")
            finally:
                clear_cognitive_caches()
                del llm, base_model, base_tok, qwen_model, qwen_tok
                unload_gpu_model()

        return [d for _, _, d in items]

    def _load_active_ranker() -> Any:
        rp = dirs["models"] / "niche_ranker.joblib"
        if rp.exists():
            try:
                return MatchedPairBradleyTerryRanker.load(rp)
            except Exception as exc:
                print(f"[WARN] Could not load niche_ranker.joblib ({exc}); falling back to heuristic.")
        return None

    def _attach_diagnosis_and_proxy(vp: Path, data: dict, ranker: Any) -> dict:
        feats = extract_feature_vector(data)
        data["feature_vector"] = feats
        has_speech = (data.get("summary_kpis") or {}).get("has_speech")
        diag = ranker.diagnose_draft(feats) if ranker is not None else compute_heuristic_score(feats, has_speech=has_speech)
        data["diagnosis"] = diag
        data["timestamped_fixes"] = generate_timestamped_fixes(data, diag, top_k=3)

        # Transcode compact scrubbing proxy MP4 (360x640, 8-bit yuv420p, -g 12, +faststart)
        local_in = work_dir / f"proxy_in_{data.get('video_fingerprint', vp.stem)}{vp.suffix or '.mp4'}"
        local_out = work_dir / f"proxy_out_{data.get('video_fingerprint', vp.stem)}.mp4"
        shutil.copy2(vp, local_in)
        try:
            transcode_war_room_proxy(local_in, local_out, profile, maxrate_kbps=580)
            data["proxy_mp4_path"] = str(local_out)
        except Exception as exc:
            print(f"  [WARN] Proxy transcode skipped for {vp.name}: {exc}")
        finally:
            if local_in.exists():
                local_in.unlink()
        return data

    def _publish_war_room_bundle(prepared: List[dict], base_name: str, cal_report: Optional[dict]) -> List[Path]:
        """Stages War Room inside isolated bundle_dir, exports HTML (or folder + .zip if external media), cleans temps."""
        out_paths: List[Path] = []
        bundle_dir = work_dir / base_name
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir, ignore_errors=True)
        bundle_dir.mkdir(parents=True, exist_ok=True)
        local_zip = work_dir / f"{base_name}.zip"
        try:
            build_war_room_html(
                prepared,
                bundle_dir / "index.html",
                calibration_report=cal_report,
                target_platform=target_platform,
                embed_threshold_mb=embed_threshold_mb,
            )
            media_dir = bundle_dir / "media"
            if media_dir.exists() and any(media_dir.glob("*.mp4")):
                drive_bundle = dirs["reports"] / base_name
                drive_bundle.mkdir(parents=True, exist_ok=True)
                drive_index = drive_bundle / "index.html"
                atomic_copy_to_drive(bundle_dir / "index.html", drive_index)
                out_paths.append(drive_index)
                drive_media = drive_bundle / "media"
                drive_media.mkdir(parents=True, exist_ok=True)
                for mp in sorted(media_dir.glob("*.mp4")):
                    dst = drive_media / mp.name
                    atomic_copy_to_drive(mp, dst)
                    out_paths.append(dst)
                shutil.make_archive(str(work_dir / base_name), "zip", root_dir=bundle_dir)
                drive_zip = dirs["reports"] / f"{base_name}.zip"
                atomic_copy_to_drive(local_zip, drive_zip)
                out_paths.append(drive_zip)
            else:
                drive_html = dirs["reports"] / f"{base_name}.html"
                atomic_copy_to_drive(bundle_dir / "index.html", drive_html)
                out_paths.append(drive_html)
        finally:
            for item in prepared:
                mp_s = item.pop("proxy_mp4_path", None)
                if mp_s and Path(mp_s).exists():
                    Path(mp_s).unlink()
            if local_zip.exists():
                local_zip.unlink()
            shutil.rmtree(bundle_dir, ignore_errors=True)
        return out_paths

    def _fit_and_save_ranker(pairs_meta: List[dict], telemetry_by_fp: Dict[str, dict]) -> dict:
        X_pos, X_neg, creators, metas = [], [], [], []
        for pm in pairs_meta:
            t_out = telemetry_by_fp.get(pm["outlier_fp"])
            t_flop = telemetry_by_fp.get(pm["flop_fp"])
            if not (t_out and t_flop):
                continue
            f_out = extract_feature_vector(t_out)
            f_flop = extract_feature_vector(t_flop)
            X_pos.append([f_out[c] for c in FEATURE_COLS])
            X_neg.append([f_flop[c] for c in FEATURE_COLS])
            creators.append(pm["creator_id"])
            metas.append(pm)

        ranker = MatchedPairBradleyTerryRanker(FEATURE_COLS)
        report = ranker.fit_and_validate(
            np.array(X_pos),
            np.array(X_neg),
            creators,
            metas=metas,
            n_permutations=500,
            allow_single_creator_fallback=True,
        )

        active_path = dirs["models"] / "niche_ranker.joblib"
        if active_path.exists():
            snap = dirs["snapshots"] / f"niche_ranker_{run_ts}.joblib"
            shutil.copy2(active_path, snap)
        local_model = work_dir / "niche_ranker.joblib"
        ranker.save(local_model)
        atomic_copy_to_drive(local_model, active_path)
        if local_model.exists():
            local_model.unlink()
        print(
            f"✓ Saved niche_ranker.joblib | Gate={report['trust_gate']} | "
            f"Strategy={report.get('cv_strategy', 'LOCO')} | CV={report['loco_pairwise_accuracy']} | p={report['permutation_p_value']}"
        )
        return report

    def _run_selected_mode() -> List[Path]:
        outputs: List[Path] = []

        if mode == "PRE_SHOOT_CONCEPT_KILLER":
            csv_path = dirs["concepts"] / concepts_csv
            if not csv_path.exists():
                raise FileNotFoundError(
                    f"Upload ideas.csv to {csv_path} first (columns: idea_id,hook_line,premise,payoff)."
                )
            concepts: List[dict] = []
            with open(csv_path, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for idx, raw_row in enumerate(reader):
                    row = {
                        str(k).strip(): ("" if v is None else str(v).strip())
                        for k, v in raw_row.items()
                        if k is not None
                    }
                    if not any(row.values()):
                        continue
                    if not row.get("idea_id"):
                        row["idea_id"] = f"idea_{idx + 1:03d}"
                    concepts.append(row)
            if not concepts:
                raise ValueError(f"{csv_path} has 0 concept rows.")

            base_m = base_t = q_m = q_t = llm = None
            try:
                precomp_surp = None
                if is_api_backend(llm_backend):
                    llm = _build_api_llm()
                    print(f"  [CONCEPTS] Using API backend: {llm_backend} ({llm.model})")
                else:
                    # Strict sequential Base LM -> unload -> Qwen3-8B (never co-reside on T4/L4)
                    print("  [CONCEPTS] Loading Qwen/Qwen3-1.7B-Base for hook surprisal...")
                    base_m, base_t, _ = load_surprisal_base_model("Qwen/Qwen3-1.7B-Base")
                    precomp_surp = compute_concept_hook_surprisals(concepts, base_m, base_t)
                    clear_cognitive_caches()
                    del base_m, base_t
                    base_m = base_t = None
                    unload_gpu_model()
                    _maybe_evict_hf_cache(22.0)

                    print("  [CONCEPTS] Loading Qwen/Qwen3-8B for 6-persona kill gate + pairwise duels...")
                    q_m, q_t, _ = load_qwen_text_model("Qwen/Qwen3-8B")
                    llm = LocalQwenBackend(q_m, q_t)

                scored = run_preshoot_concept_killer(
                    concepts,
                    niche,
                    llm,
                    base_model=None,
                    base_tokenizer=None,
                    precomputed_hook_surprisals=precomp_surp,
                    greenlight_frac=greenlight_frac,
                )
            finally:
                clear_cognitive_caches()
                del llm, base_m, base_t, q_m, q_t
                unload_gpu_model()

            local_csv = work_dir / f"scored_{run_ts}.csv"
            fieldnames = list(scored[0].keys())
            with open(local_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                for row in scored:
                    w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in row.items()})
            drive_csv = dirs["concepts"] / f"scored_{run_ts}.csv"
            atomic_copy_to_drive(local_csv, drive_csv)
            local_csv.unlink(missing_ok=True)
            outputs.append(drive_csv)

            local_html = work_dir / f"{run_ts}_concepts.html"
            build_concepts_html(scored, niche, local_html)
            drive_html = dirs["reports"] / f"{run_ts}_concepts.html"
            atomic_copy_to_drive(local_html, drive_html)
            local_html.unlink(missing_ok=True)
            outputs.append(drive_html)
            return outputs

        if mode == "THUMBNAIL_AB_DUEL":
            imgs = sorted(
                p for p in dirs["thumbnails"].iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not imgs:
                raise FileNotFoundError(
                    f"Drop 2–12 cover/thumbnail images ({', '.join(IMAGE_EXTENSIONS)}) into {dirs['thumbnails']} "
                    f"before running THUMBNAIL_AB_DUEL (optional rivals go in {dirs['thumbnails_competitors']})."
                )
            comps = sorted(
                p
                for p in dirs["thumbnails_competitors"].iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            llm = None
            v_model = None
            if is_api_backend(llm_backend):
                llm = _build_api_llm()
                v_model = "deepseek-flash" if llm_backend == "DEEPSEEK_OFFICIAL_API" else api_model
                print(f"  [THUMBNAILS] Swap-tested multimodal duels via {llm_backend} ({v_model}) across {len(imgs)} covers...")
            else:
                print("  [THUMBNAILS] Running deterministic visual physics only (switch to DEEPSEEK_OFFICIAL_API for swap-tested VLM duels).")

            device_str = "cuda" if profile.tier != "CPU" else "cpu"
            report = run_thumbnail_ab_duel(
                imgs,
                surface=thumb_surface,
                niche=niche,
                headline_or_title=video_title,
                content_premise=video_premise,
                llm=llm,
                competitor_paths=comps,
                device=device_str,
                vision_model=v_model,
            )

            csv_cols = [
                "rank", "verdict", "filename", "width", "height", "aspect_label",
                "final_score", "physics_score", "bt_win_prob_vs_avg", "raw_duel_win_rate",
                "focal_clarity", "visual_clutter_score", "subband_entropy",
                "mobile_squint_pct", "mobile_ocr_survival_pct", "ocr_word_count",
                "title_redundancy_pct", "ui_hard_collision_pct", "ui_ocr_collision_pct",
                "cross_crop_loss_pct", "dual_mode_survival_score", "dark_mode_bleed",
                "light_mode_bleed", "clickbait_risk_mean", "feed_saliency_share_pct",
                "feed_color_isolation", "siglip2_title_align", "ocr_text",
            ]
            local_csv = work_dir / f"thumbnails_{run_ts}.csv"
            with open(local_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
                w.writeheader()
                for row in report["thumbnails"]:
                    w.writerow({c: row.get(c, "") for c in csv_cols})
            drive_csv = dirs["thumbnails"] / f"thumbnails_{run_ts}.csv"
            atomic_copy_to_drive(local_csv, drive_csv)
            local_csv.unlink(missing_ok=True)
            outputs.append(drive_csv)

            local_html = work_dir / f"{run_ts}_thumbnails.html"
            build_thumbnails_html(report, local_html)
            drive_html = dirs["reports"] / f"{run_ts}_thumbnails.html"
            atomic_copy_to_drive(local_html, drive_html)
            local_html.unlink(missing_ok=True)
            outputs.append(drive_html)
            return outputs

        if mode == "ANALYZE_INBOX_AB_DUEL":
            vids = sorted([p for p in dirs["inbox"].iterdir() if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm")])
            if not vids:
                raise FileNotFoundError(f"Drop 1–3 videos into {dirs['inbox']} before running ANALYZE_INBOX_AB_DUEL.")
            ranker = _load_active_ranker()
            cal_report = ranker.validation_report_ if ranker is not None else None
            items = _extract_signals_with_resume(vids)
            enriched = _enrich_cognitive_with_resume(items, ranker=ranker)

            prepared = [_attach_diagnosis_and_proxy(vp, d, ranker) for (vp, _, _), d in zip(items, enriched)]
            outputs.extend(_publish_war_room_bundle(prepared, f"{run_ts}_war_room", cal_report))
            return outputs

        if mode == "CALIBRATE_NICHE_PAIRS":
            pairs = discover_drive_pairs(dirs["pairs"])
            if len(pairs) < 4:
                raise ValueError(f"Found only {len(pairs)} matched pairs in {dirs['pairs']}. Add at least 4+ pairs.")
            n_creators = len({p["creator_id"] for p in pairs})
            if n_creators < 2:
                print(
                    f"[WARN] Single-creator calibration ({n_creators} creator, {len(pairs)} pairs) — enabling SINGLE_CREATOR_INTERNAL_CV fallback."
                )
            all_vids: List[Path] = []
            pairs_meta: List[dict] = []
            fp_to_path: Dict[str, Path] = {}
            outlier_fps: List[str] = []
            for p in pairs:
                op = Path(p["outlier_path"])
                fp = Path(p["flop_path"])
                o_fp = compute_video_fingerprint(op)
                f_fp = compute_video_fingerprint(fp)
                fp_to_path[o_fp] = op
                fp_to_path[f_fp] = fp
                outlier_fps.append(o_fp)
                all_vids.extend([op, fp])
                pairs_meta.append({**p, "outlier_fp": o_fp, "flop_fp": f_fp})

            ranker = _load_active_ranker()
            items = _extract_signals_with_resume(all_vids)
            enriched = _enrich_cognitive_with_resume(items, ranker=ranker)
            by_fp = {d["video_fingerprint"]: d for d in enriched}
            report = _fit_and_save_ranker(pairs_meta, by_fp)
            outputs.append(dirs["models"] / "niche_ranker.joblib")

            # Showcase top-2 ranked OUTLIER exemplars inside isolated War Room bundle
            ranker = MatchedPairBradleyTerryRanker.load(dirs["models"] / "niche_ranker.joblib")
            seen_out: List[str] = []
            for ofp in outlier_fps:
                if ofp in by_fp and ofp not in seen_out:
                    seen_out.append(ofp)
            scored_out = []
            for ofp in seen_out:
                ex = by_fp[ofp]
                sc = float(ranker.diagnose_draft(extract_feature_vector(ex)).get("win_prob_vs_niche_outlier_median", 0.0))
                scored_out.append((sc, ofp, ex))
            scored_out.sort(key=lambda t: t[0], reverse=True)
            exemplars = [_attach_diagnosis_and_proxy(fp_to_path[ofp], ex, ranker) for _, ofp, ex in scored_out[:2]]
            outputs.extend(_publish_war_room_bundle(exemplars, f"{run_ts}_calibration_war_room", report))
            return outputs

        if mode == "LOG_REAL_OUTCOME":
            win_path = dirs["inbox"] / outcome_winner_file
            flop_path = dirs["inbox"] / outcome_flop_file
            if not (win_path.exists() and flop_path.exists()):
                raise FileNotFoundError(f"Expected {win_path} and {flop_path} inside Drive inbox/.")
            if outcome_winner_views <= outcome_flop_views:
                raise ValueError(
                    f"OUTCOME_WINNER_VIEWS ({outcome_winner_views}) must be strictly greater than "
                    f"OUTCOME_FLOP_VIEWS ({outcome_flop_views})."
                )
            win_fp = compute_video_fingerprint(win_path)
            flop_fp = compute_video_fingerprint(flop_path)
            if win_fp == flop_fp:
                raise ValueError(
                    "Winner and flop files are byte-identical (same fingerprint). Check OUTCOME_WINNER_FILE / OUTCOME_FLOP_FILE."
                )

            meta = {
                "creator_id": outcome_creator_id,
                "is_self_user": outcome_creator_id.upper() in ("SELF_USER", "SELF"),
                "posted_date": datetime.now(timezone.utc).isoformat(),
                "outlier_views": outcome_winner_views,
                "flop_views": outcome_flop_views,
                "notes": outcome_notes,
            }

            # Deduplicate matching (outlier_fp, flop_fp) pair -> update meta.json in place
            existing_pair_dir = None
            for ep in discover_drive_pairs(dirs["pairs"]):
                if (
                    compute_video_fingerprint(Path(ep["outlier_path"])) == win_fp
                    and compute_video_fingerprint(Path(ep["flop_path"])) == flop_fp
                ):
                    existing_pair_dir = Path(ep["outlier_path"]).parent
                    break

            if existing_pair_dir is not None:
                pair_dir = existing_pair_dir
                print(
                    f"  [UPDATE] Existing pair matched ({win_fp} vs {flop_fp}) — updating meta.json in {pair_dir.name}."
                )
            else:
                pair_dir = dirs["pairs"] / outcome_creator_id / f"outcome_{run_ts}"
                pair_dir.mkdir(parents=True, exist_ok=True)
                out_ext = win_path.suffix.lower() or ".mp4"
                flop_ext = flop_path.suffix.lower() or ".mp4"
                shutil.copy2(win_path, pair_dir / f"outlier{out_ext}")
                shutil.copy2(flop_path, pair_dir / f"flop{flop_ext}")
            (pair_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            log_path = dirs["outcomes"] / "real_outcomes.jsonl"
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": run_ts, "winner": outcome_winner_file, "flop": outcome_flop_file, **meta}) + "\n")
            outputs.append(log_path)

            # Immediately refit ranker from cached telemetry JSONs (ZERO GPU needed; ignore FORCE_RECOMPUTE_CACHE!)
            pairs = discover_drive_pairs(dirs["pairs"])
            pairs_meta, by_fp, missing_uncached = [], {}, []
            for p in pairs:
                op, fp = Path(p["outlier_path"]), Path(p["flop_path"])
                o_fp, f_fp = compute_video_fingerprint(op), compute_video_fingerprint(fp)
                o_d = _load_cached_telemetry(o_fp, ignore_force_flag=True)
                f_d = _load_cached_telemetry(f_fp, ignore_force_flag=True)
                if o_d and f_d:
                    by_fp[o_fp] = o_d
                    by_fp[f_fp] = f_d
                    pairs_meta.append({**p, "outlier_fp": o_fp, "flop_fp": f_fp})
                else:
                    if not o_d:
                        missing_uncached.append(f"{op.parent.name}/{op.name}")
                    if not f_d:
                        missing_uncached.append(f"{fp.parent.name}/{fp.name}")
            if missing_uncached:
                print(
                    f"  [WARN] Skipping uncached pair files (run ANALYZE or CALIBRATE on GPU first): {', '.join(missing_uncached)}"
                )

            if len(pairs_meta) >= 4:
                _fit_and_save_ranker(pairs_meta, by_fp)
                outputs.append(dirs["models"] / "niche_ranker.joblib")
            else:
                print(
                    f"Logged outcome! Cached pairs={len(pairs_meta)}/4 — refit activates once >=4 cached pairs exist (solo SELF_USER supported)."
                )
            return outputs

        raise ValueError(f"Unknown MODE: {mode}")

    try:
        outputs = _run_selected_mode()
        print("\n✅ ALL OUTPUTS VERIFIED ON GOOGLE DRIVE:")
        for f in outputs:
            print(f"   • {f} ({f.stat().st_size / (1024 * 1024):.2f} MB)")
        safe_shutdown_colab(outputs, auto_unassign=(auto_unassign and not defer_shutdown))
        return outputs
    except Exception:
        err_log = dirs["logs"] / f"{run_ts}_error.log"
        local_err = work_dir / "error.log"
        local_err.parent.mkdir(parents=True, exist_ok=True)
        local_err.write_text(traceback.format_exc(), encoding="utf-8")
        try:
            atomic_copy_to_drive(local_err, err_log)
            print(f"❌ Fatal error saved to Drive: {err_log}")
        except Exception:
            pass
        traceback.print_exc()
        if unassign_on_error and not defer_shutdown:
            print("⏳ Unassigning runtime in 20s to prevent overnight CU burn (interrupt cell to keep alive)...")
            time.sleep(20)
            safe_shutdown_colab(
                [err_log] if err_log.exists() else [],
                auto_unassign=True,
                force_unassign_on_flush_fail=True,
            )
        raise
