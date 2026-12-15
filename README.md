# NeuroLab — Viral Outlier Engine v2.2 (Google Colab Pro)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/umerhammaz/viral-outlier-engine/blob/main/Viral_Outlier_Engine_Colab_Pro.ipynb)

A **100% commercial-safe, zero-local-GPU, zero-gated-token** video analysis and matched-pair outlier calibration engine built to run inside **Google Colab Pro**. All Python modules live in this repository, so **`Viral_Outlier_Engine_Colab_Pro.ipynb` is a tiny 1-cell launcher (~5 KB)** that auto-fetches updates from GitHub without hanging the Colab UI.

## What's New in v2.2
- **Thin 1-Cell Colab Launcher:** `Viral_Outlier_Engine_Colab_Pro.ipynb` shrank from `454.6 KB` (10 cells) to a `~5 KB` single-cell GitHub auto-sync runner powered by `engine/runner.py`.
- **Stage -1 Canonical Normalizer:** Auto-rotates, converts to 8-bit `yuv420p` CFR H.264 (`<=1080` short side), and handles HDR 10-bit `.mov`/VFR/WebM/MKV cleanly before any downstream model runs.
- **Zero-OOM GPU Lifecycle:** `DEEPSEEK_OFFICIAL_API` keeps peak VRAM `~3.4 GB` (`Qwen3-1.7B-Base` only + native multimodal `deepseek-flash` vision); `LOCAL_QWEN3_COLAB` uses strict sequential unload (never co-residing `1.7B-Base` + `8B`). `mediapipe` removed (no `numpy<2` ABI break); `cuBLAS`/`cuDNN` preload for `ctranslate2`.
- **Statistically Honest Calibration:** Supports solo `SELF_USER` (`SINGLE_CREATOR_INTERNAL_CV`) with exact $2^{n-1}$ enumeration for `n <= 10` using a **strictly proper OOF Bradley-Terry log-loss** permutation statistic (`oof_log_loss`), silent-clip neutralization, and `OUTLIER_FRONTIER_READY` status detection.
- **Multilingual Unicode Narrative Engine:** Script-agnostic tokenizer preserving Devanagari combining marks (`Mn`/`Mc`/`Me`), Hinglish, Spanish, and CJK char counts; callback-loop proximity snapping; 0-LLM-call bypass on silent clips; **AI Surgical 0–3s Hook Rewrites** verified against Goldilocks Shannon surprisal.
- **Upgraded M3X Material 3 Expressive Dashboards:** Both the War Room and Concept Killer reports use **[M3X UI](https://m3x.umer.ai)** (sticky App Bar, interactive **Theme Studio** side sheet with Light/Dark/Scheme/Seed controls, spring Tabs, Filter Chips, Connected Zoom Group, Wavy Greenlight Progress, **sortable sticky-header Concept Killer table**, Snackbar toasts, and offline fallback), plus live surprisal-colored **Karaoke Transcript Strip**, **UI-Collision red pill (`>=20%`)**, **AI Surgical Hook Rewrites card**, **1-click `⬇ Export Cut-List (.md)`**, and keyboard shortcuts (`Space`, `←/→`, `Shift+←/→`, `H`, `Z`, `L`, `1–4`).

## Official DeepSeek V4.1 API Quickstart (Recommended Default)
1. Click **[Open In Colab](https://colab.research.google.com/github/umerhammaz/viral-outlier-engine/blob/main/Viral_Outlier_Engine_Colab_Pro.ipynb)** above.
2. Open Colab's **🔑 Secrets** sidebar, add **`DEEPSEEK_API_KEY`**, and toggle **Notebook access ON**.
3. Keep `LLM_BACKEND = "DEEPSEEK_OFFICIAL_API"` and `DEEPSEEK_MODEL = "deepseek-flash"` (`DeepSeek-V4.1-Flash-1214`, or switch to `"deepseek-v4-pro"`). `deepseek-flash` handles Open Loops, 12-Persona Council, Concept Killer, Hook Rewrites, and native multimodal Frame-0/Final-Frame critique (`thinking: disabled` for strict JSON), while tiny local `Qwen/Qwen3-1.7B-Base` handles exact Shannon word surprisal.

## Google Colab Pro Quickstart
1. **Choose Runtime:**
   - **CPU** for `PRE_SHOOT_CONCEPT_KILLER` (with `DEEPSEEK_OFFICIAL_API`) or `LOG_REAL_OUTCOME`.
   - **L4 GPU** *(recommended)* or **T4 GPU** for `ANALYZE_INBOX_AB_DUEL` or `CALIBRATE_NICHE_PAIRS`.
2. **Google Drive Folder Tree** (auto-created at `/MyDrive/NeuroLab/` on first run):
   ```text
   /MyDrive/NeuroLab/
   ├── inbox/                                  # Drop 1 video or hook_A.mp4, hook_B.mp4, hook_C.mp4
   ├── pairs/<creator_id>/pair_01/             # outlier.mp4 (>=10x median) + flop.mp4 (<=0.5x median) + optional meta.json
   ├── concepts/ideas.csv                      # Loop 1 input (see sample_ideas.csv)
   ├── cache/telemetry/                        # Auto crash-safe resume checkpoints
   ├── outcomes/real_outcomes.jsonl            # Logged Trial Reels / Shorts results
   ├── models/niche_ranker.joblib              # Persisted calibrated Bradley-Terry ranker
   └── reports/                                # Offline *_war_room.html & *_concepts.html dashboards
   ```
3. **Click ▶ Play** on the single cell (or **`Runtime → Run all`**). Colab pulls this repo automatically, runs the selected mode, verifies outputs on Drive, and auto-disconnects to stop CU billing.
4. **Open `*_war_room.html`** in Chrome, Edge, or Safari to scrub frame-by-frame with live Turbo-Alpha saliency heatmaps, 2026 UI safe zones, 4 synchronized telemetry tracks, synced A/B/C Hook Duel players, 12-Persona Tail Council, Karaoke surprisal transcript, and Hook Rewrites.

## Local Preview (Zero GPU Required)
Open `demo_war_room.html` and `demo_concepts.html` directly in your browser to explore the offline War Room UI immediately.

## Files in This Repository
- `Viral_Outlier_Engine_Colab_Pro.ipynb` — Thin 1-cell Colab launcher (~5 KB) that auto-syncs this repo from GitHub.
- `engine/runner.py` — Colab bootstrap (`uv` ABI-safe installer, `cuBLAS`/`cuDNN` preload, UNISAL clone) + 4-mode dispatcher (`PRE_SHOOT_CONCEPT_KILLER`, `ANALYZE_INBOX_AB_DUEL`, `CALIBRATE_NICHE_PAIRS`, `LOG_REAL_OUTCOME`).
- `engine/colab_runtime.py` — Colab hardware profiler, live NVENC probe, Stage -1 `prepare_canonical_video()` normalizer, 2026 UI safe zones, atomic Drive flush & `runtime.unassign()`, 0.5s-GOP proxy transcoder.
- `engine/signals.py` — Zero-leakage causal `V-JEPA 2`, patched `UNISAL` (+ FFT / OpenCV Haar face cascade fallback), `SigLIP 2`, `faster-whisper`, `PySceneDetect`, `RapidOCR` v3, `librosa`, mute-safe silent WAV path.
- `engine/cognitive.py` — Apache-2.0 `Qwen3` loaders, Official DeepSeek V4.1 / OpenAI-compat backend (`thinking: disabled` + native multimodal vision), Oh & Schuler (EMNLP 2024) BOW-corrected Shannon surprisal, multilingual Unicode gates, Curiosity Debt / Zero-Exit-Ramp / Tri-Signal Loop engine, anti-sycophancy 12-Persona Council, Loop 1 Pre-Shoot Concept Killer, AI Surgical 0–3s Hook Rewriter.
- `engine/ranker.py` — 22-feature Same-Creator Matched-Pair Bradley-Terry Ranker + LOOCV / solo `SELF_USER` CV + exact/MC `oof_log_loss` permutation test + silent-clip neutralization + linear SHAP strengths & surgical edits.
- `engine/war_room_html.py` — M3X UI (`https://m3x.umer.ai`) Material 3 Expressive War Room (Theme Studio, spring Tabs, Slider, Snackbar toasts, Karaoke surprisal strip, Hook Rewrites, UI-Collision pill, `.md` Cut-List export) & sortable/filterable Concept Killer dashboard builders.
- `build_notebook.py` — Generates the thin 1-cell `Viral_Outlier_Engine_Colab_Pro.ipynb`.
- `sample_ideas.csv` — Starter template for Loop 1 (`PRE_SHOOT_CONCEPT_KILLER`).
- `tests/verify_engine.py` — 10-part local CPU verification suite (ES6 lexer, XSS/`NaN` canary, Edge headless Chromium V8 DOM verification) & demo generator.
