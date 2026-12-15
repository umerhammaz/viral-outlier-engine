# NeuroLab — Viral Outlier Engine v2.2 (Google Colab Pro)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/umerhammaz/viral-outlier-engine/blob/main/Viral_Outlier_Engine_Colab_Pro.ipynb)

A **100% commercial-safe, zero-local-GPU, zero-gated-token** video analysis and matched-pair outlier calibration engine built to run inside **Google Colab Pro**. All Python modules live in this repository, so **`Viral_Outlier_Engine_Colab_Pro.ipynb` is a tiny 1-cell launcher (~5 KB)** that auto-fetches updates from GitHub without hanging the Colab UI.

## What's New in v2.2
- **Zero-Clutter 1-Click Colab Studio UI (`engine/colab_ui.py`):** `Viral_Outlier_Engine_Colab_Pro.ipynb` is now a `~3 KB` single-button launcher (zero `# @param` wall!) that mounts Drive and opens a calm, monochrome-first **M3X NeuroLab Studio** panel with 5 mode tabs, explicit editable folder path fields + live scanning, **drag-and-drop thumbnail/CSV uploading with live previews**, collapsible Advanced Settings, non-blocking live log streaming, and 1-click report downloads.
- **Stage -1 Canonical Normalizer:** Auto-rotates, converts to 8-bit `yuv420p` CFR H.264 (`<=1080` short side), and handles HDR 10-bit `.mov`/VFR/WebM/MKV cleanly before any downstream model runs.
- **Zero-OOM GPU Lifecycle:** `DEEPSEEK_OFFICIAL_API` keeps peak VRAM `~3.4 GB` (`Qwen3-1.7B-Base` only + native multimodal `deepseek-flash` vision); `LOCAL_QWEN3_COLAB` uses strict sequential unload (never co-residing `1.7B-Base` + `8B`). `mediapipe` removed (no `numpy<2` ABI break); `cuBLAS`/`cuDNN` preload for `ctranslate2`.
- **Statistically Honest Calibration:** Supports solo `SELF_USER` (`SINGLE_CREATOR_INTERNAL_CV`) with exact $2^{n-1}$ enumeration for `n <= 10` using a **strictly proper OOF Bradley-Terry log-loss** permutation statistic (`oof_log_loss`), silent-clip neutralization, and `OUTLIER_FRONTIER_READY` status detection.
- **Multilingual Unicode Narrative Engine:** Script-agnostic tokenizer preserving Devanagari combining marks (`Mn`/`Mc`/`Me`), Hinglish, Spanish, and CJK char counts; callback-loop proximity snapping; 0-LLM-call bypass on silent clips; **AI Surgical 0–3s Hook Rewrites** verified against Goldilocks Shannon surprisal.
- **Universal Visual Cover & Thumbnail Lab (Mode 5 — `THUMBNAIL_AB_DUEL`):** Works across **every platform & web article** (`AUTO_UNIVERSAL`, `YOUTUBE_16X9`, `SHORTS_REELS_TIKTOK_9X16`, `INSTAGRAM_FEED_4X5`, `WEB_ARTICLE_OG_DISCOVER` w/ Google Discover `>=1200px` check, `SQUARE_1X1`, `PINTEREST_2X3`). Combines Rosenholtz-inspired visual clutter & subband entropy, `UNISAL (SALICON)` / FFT+Haar eye-tracking heatmaps, Dual-Scale `168px` mobile squint & OCR legibility, dark (`#0F0F0F`) / light (`#FFFFFF`) edge-bleed checks, optional **competitor 3×2 feed pop-out**, and **swap-tested DeepSeek V4.1-Flash multimodal duels** with **Position-Bias Bradley-Terry MLE** calibration (`logit P(Left) = β_i - β_j + γ_pos`).
- **Upgraded M3X Material 3 Expressive Dashboards:** War Room, Concept Killer, and **Universal Thumbnail Lab** reports all use **[M3X UI](https://m3x.umer.ai)** (sticky App Bar, interactive **Theme Studio** side sheet with Light/Dark/Scheme/Seed controls, spring Tabs, Filter Chips, Connected Zoom Group, Wavy Greenlight Progress, **sortable sticky-header tables**, **Multi-Platform Feed Simulator**, **Swap-Consistency Matrix**, Snackbar toasts, and offline fallback), plus live surprisal-colored **Karaoke Transcript Strip**, **UI-Collision red pill (`>=20%`)**, **AI Surgical Hook Rewrites card**, **1-click `⬇ Export Cut-List (.md)`**, and keyboard shortcuts.

## Official DeepSeek V4.1 API Quickstart (Recommended Default)
1. Click **[Open In Colab](https://colab.research.google.com/github/umerhammaz/viral-outlier-engine/blob/main/Viral_Outlier_Engine_Colab_Pro.ipynb)** above.
2. Open Colab's **🔑 Secrets** sidebar, add **`DEEPSEEK_API_KEY`**, and toggle **Notebook access ON**.
3. Keep `LLM_BACKEND = "DEEPSEEK_OFFICIAL_API"` and `DEEPSEEK_MODEL = "deepseek-flash"` (`DeepSeek-V4.1-Flash-1214`, or switch to `"deepseek-v4-pro"`). `deepseek-flash` handles Open Loops, 12-Persona Council, Concept Killer, Hook Rewrites, and native multimodal Frame-0/Final-Frame critique (`thinking: disabled` for strict JSON), while tiny local `Qwen/Qwen3-1.7B-Base` handles exact Shannon word surprisal.

## Google Colab Pro Quickstart
1. **Choose Runtime:**
   - **CPU** for `PRE_SHOOT_CONCEPT_KILLER` (with `DEEPSEEK_OFFICIAL_API`), `THUMBNAIL_AB_DUEL` (with `DEEPSEEK_OFFICIAL_API`), or `LOG_REAL_OUTCOME`.
   - **L4 GPU** *(recommended)* or **T4 GPU** for `ANALYZE_INBOX_AB_DUEL`, `CALIBRATE_NICHE_PAIRS`, or GPU-boosted `THUMBNAIL_AB_DUEL` (`UNISAL (SALICON)` + `SigLIP 2`).
2. **Google Drive Folder Tree** (auto-created at `/MyDrive/NeuroLab/` on first run):
   ```text
   /MyDrive/NeuroLab/
   ├── inbox/                                  # Drop 1 video or hook_A.mp4, hook_B.mp4, hook_C.mp4
   ├── pairs/<creator_id>/pair_01/             # outlier.mp4 (>=10x median) + flop.mp4 (<=0.5x median) + optional meta.json
   ├── concepts/ideas.csv                      # Loop 1 input (see sample_ideas.csv)
   ├── thumbnails/                             # Mode 5: Drop 2–12 .png/.jpg/.webp covers/thumbnails (+ optional competitors/)
   │   └── competitors/                        # Optional: 3–8 niche rival covers for real 3×2 Feed Pop-Out scoring
   ├── cache/telemetry/                        # Auto crash-safe resume checkpoints
   ├── outcomes/real_outcomes.jsonl            # Logged Trial Reels / Shorts results
   ├── models/niche_ranker.joblib              # Persisted calibrated Bradley-Terry ranker
   └── reports/                                # Offline *_war_room.html, *_concepts.html & *_thumbnails.html dashboards
   ```
3. **Click ▶ Play** on the single cell (or **`Runtime → Run all`**). Colab pulls this repo automatically, runs the selected mode, verifies outputs on Drive, and auto-disconnects to stop CU billing.
4. **Open `*_war_room.html`** in Chrome, Edge, or Safari to scrub frame-by-frame with live Turbo-Alpha saliency heatmaps, 2026 UI safe zones, 4 synchronized telemetry tracks, synced A/B/C Hook Duel players, 12-Persona Tail Council, Karaoke surprisal transcript, and Hook Rewrites.

## Local Preview (Zero GPU Required)
Open `demo_colab_studio.html`, `demo_war_room.html`, `demo_concepts.html`, and `demo_thumbnails.html` directly in your browser to explore the offline M3X dashboards immediately.

## Files in This Repository
- `Viral_Outlier_Engine_Colab_Pro.ipynb` — Zero-clutter 1-click Colab launcher (~3 KB) that mounts Drive and opens NeuroLab Studio.
- `engine/colab_ui.py` — Calm monochrome-first M3X NeuroLab Studio Control Panel (5 progressive-disclosure mode tabs, custom folder inputs, drag-and-drop uploads, live log streaming, 1-click downloads).
- `engine/runner.py` — Colab bootstrap (`uv` ABI-safe installer, `cuBLAS`/`cuDNN` preload, UNISAL clone) + 5-mode dispatcher with custom folder overrides and deferred shutdown.
- `engine/thumbnails.py` — Universal multi-aspect cover & thumbnail physics engine (7 platform/web surfaces, Rosenholtz clutter & subband entropy, `UNISAL (SALICON)` / FFT+LAB+Haar saliency, Dual-Scale mobile OCR, dual-mode edge-bleed, 3×2 competitor pop-out, swap-tested Position-Bias Bradley-Terry MLE).
- `engine/colab_runtime.py` — Colab hardware profiler, live NVENC probe, Stage -1 `prepare_canonical_video()` normalizer, 2026 UI safe zones, atomic Drive flush & `runtime.unassign()`, 0.5s-GOP proxy transcoder.
- `engine/signals.py` — Zero-leakage causal `V-JEPA 2`, patched `UNISAL` (+ FFT / OpenCV Haar face cascade fallback), `SigLIP 2`, `faster-whisper`, `PySceneDetect`, `RapidOCR` v3, `librosa`, mute-safe silent WAV path.
- `engine/cognitive.py` — Apache-2.0 `Qwen3` loaders, Official DeepSeek V4.1 / OpenAI-compat backend (`thinking: disabled` + native multimodal vision), Oh & Schuler (EMNLP 2024) BOW-corrected Shannon surprisal, multilingual Unicode gates, Curiosity Debt / Zero-Exit-Ramp / Tri-Signal Loop engine, anti-sycophancy 12-Persona Council, Loop 1 Pre-Shoot Concept Killer, AI Surgical 0–3s Hook Rewriter.
- `engine/ranker.py` — 22-feature Same-Creator Matched-Pair Bradley-Terry Ranker + LOOCV / solo `SELF_USER` CV + exact/MC `oof_log_loss` permutation test + silent-clip neutralization + linear SHAP strengths & surgical edits.
- `engine/war_room_html.py` — M3X UI (`https://m3x.umer.ai`) Material 3 Expressive War Room, sortable Concept Killer, and **Universal Thumbnail Lab** (Multi-Platform Feed Simulator, Squint/Dark/Light/HUD/OCR toggles, Swap-Duel Matrix, Theme Studio, `.md` export) dashboard builders.
- `build_notebook.py` — Generates the thin 1-cell `Viral_Outlier_Engine_Colab_Pro.ipynb`.
- `sample_ideas.csv` — Starter template for Loop 1 (`PRE_SHOOT_CONCEPT_KILLER`).
- `tests/verify_engine.py` — 12-part local CPU verification suite (ES6 lexer, XSS/`NaN` canary, Edge headless Chromium V8 DOM verification for Studio UI + War Room + Concepts + Thumbnails) & demo generator.
