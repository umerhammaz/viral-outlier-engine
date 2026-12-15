"""Generates the ultra-lightweight 1-cell Google Colab Pro launcher notebook.

All engine Python modules live on GitHub (REPO_URL) and are auto-fetched/updated
at runtime so Colab never hangs opening a bloated notebook.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
OUT_IPYNB = ROOT / "Viral_Outlier_Engine_Colab_Pro.ipynb"

REPO_URL = "https://github.com/umerhammaz/viral-outlier-engine.git"
REPO_BRANCH = "main"
COLAB_BADGE_URL = (
    "https://colab.research.google.com/github/umerhammaz/viral-outlier-engine/blob/main/"
    "Viral_Outlier_Engine_Colab_Pro.ipynb"
)


def _to_source_lines(text: str) -> List[str]:
    return text.splitlines(keepends=True)


def _md_cell(text: str) -> Dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": _to_source_lines(text)}


def _code_cell(code: str, form: bool = False) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    if form:
        meta["cellView"] = "form"
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": _to_source_lines(code),
    }


HEADER_MD = f"""# NeuroLab — Viral Outlier Engine v2.2 (Thin 1-Cell Colab Pro Launcher)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB_BADGE_URL})

**Ultra-lightweight (~5 KB) · Auto-syncs engine code from GitHub · Zero UI hang · DeepSeek V4.1 + `Qwen3-1.7B-Base` · Zero idle CU waste.**

### 10-Second Setup
1. Open Colab's **🔑 Secrets** sidebar, add **`DEEPSEEK_API_KEY`**, paste your official DeepSeek key, and toggle **Notebook access ON** *(or switch `LLM_BACKEND` to `LOCAL_QWEN3_COLAB` for zero-API local GPU mode)*.
2. Pick your runtime:
   - **CPU** for `PRE_SHOOT_CONCEPT_KILLER` (w/ DeepSeek API), `THUMBNAIL_AB_DUEL` (w/ DeepSeek API), or `LOG_REAL_OUTCOME`.
   - **L4 GPU** *(recommended)* or **T4 GPU** for `ANALYZE_INBOX_AB_DUEL`, `CALIBRATE_NICHE_PAIRS`, or GPU-boosted `THUMBNAIL_AB_DUEL` (`UNISAL` + `SigLIP 2`).
3. Select `MODE` below and click **▶ Play** (or **`Runtime → Run all`**). Code is pulled automatically from GitHub (`{REPO_URL}`), executed, verified on Google Drive, and the VM shuts down automatically when done.
"""

LAUNCHER_CODE = f"""# @title 🚀 NeuroLab Viral Outlier Engine — Control Panel & 1-Click Runner {{ display-mode: "form" }}
import subprocess
import sys
from pathlib import Path

# --- Core Mode & Niche ---
MODE = "ANALYZE_INBOX_AB_DUEL"  # @param ["PRE_SHOOT_CONCEPT_KILLER", "THUMBNAIL_AB_DUEL", "ANALYZE_INBOX_AB_DUEL", "CALIBRATE_NICHE_PAIRS", "LOG_REAL_OUTCOME"]
NICHE = "tech & AI creators"  # @param {{type:"string"}}
TARGET_PLATFORM = "UNIVERSAL"  # @param ["UNIVERSAL", "TIKTOK", "IG_REELS", "YT_SHORTS"]
DRIVE_ROOT = "/content/drive/MyDrive/NeuroLab"  # @param {{type:"string"}}

# --- LLM Backend (Official DeepSeek V4.1 API default; or zero-API local Qwen3) ---
LLM_BACKEND = "DEEPSEEK_OFFICIAL_API"  # @param ["DEEPSEEK_OFFICIAL_API", "LOCAL_QWEN3_COLAB", "OPENAI_COMPAT_API"]
DEEPSEEK_MODEL = "deepseek-flash"  # @param ["deepseek-flash", "deepseek-v4-pro"]
API_BASE_URL = "https://openrouter.ai/api/v1"  # @param {{type:"string"}}
API_MODEL = "qwen/qwen3-8b"  # @param {{type:"string"}}
ENABLE_VLM_FRAME_CRITIQUE = True  # @param {{type:"boolean"}}

# --- Zero-CU-Waste & Crash-Safe Cache Controls ---
AUTO_UNASSIGN_ON_FINISH = True  # @param {{type:"boolean"}}
UNASSIGN_ON_ERROR = True  # @param {{type:"boolean"}}
FORCE_RECOMPUTE_CACHE = False  # @param {{type:"boolean"}}
EMBED_THRESHOLD_MB = 28.0  # @param {{type:"number"}}

# --- Mode 1: PRE_SHOOT_CONCEPT_KILLER ---
CONCEPTS_CSV = "ideas.csv"  # @param {{type:"string"}}
GREENLIGHT_FRACTION = 0.15  # @param {{type:"number"}}

# --- Mode 5: THUMBNAIL_AB_DUEL (All Social Platforms & Web Articles) ---
THUMBNAIL_SURFACE = "AUTO_UNIVERSAL"  # @param ["AUTO_UNIVERSAL", "YOUTUBE_16X9", "SHORTS_REELS_TIKTOK_9X16", "INSTAGRAM_FEED_4X5", "WEB_ARTICLE_OG_DISCOVER", "SQUARE_1X1", "PINTEREST_2X3"]
VIDEO_TITLE = ""  # @param {{type:"string"}}
VIDEO_PREMISE = ""  # @param {{type:"string"}}

# --- Mode 4: LOG_REAL_OUTCOME ---
OUTCOME_CREATOR_ID = "SELF_USER"  # @param {{type:"string"}}
OUTCOME_WINNER_FILE = "hook_B.mp4"  # @param {{type:"string"}}
OUTCOME_FLOP_FILE = "hook_A.mp4"  # @param {{type:"string"}}
OUTCOME_WINNER_VIEWS = 85000  # @param {{type:"integer"}}
OUTCOME_FLOP_VIEWS = 4200  # @param {{type:"integer"}}
OUTCOME_NOTES = "Stronger Frame-0 clarity and delayed payoff"  # @param {{type:"string"}}

# --- GitHub Source (auto-fetched & kept fresh on every run) ---
REPO_URL = "{REPO_URL}"  # @param {{type:"string"}}
REPO_BRANCH = "{REPO_BRANCH}"  # @param {{type:"string"}}

REPO_DIR = Path("/content/viral-outlier-engine")
if (REPO_DIR / ".git").exists():
    print(f"Updating engine from {{REPO_URL}} ({{REPO_BRANCH}})...")
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "--depth", "1", "origin", REPO_BRANCH], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "reset", "--hard", "FETCH_HEAD"], check=True)
else:
    print(f"Cloning engine from {{REPO_URL}} ({{REPO_BRANCH}})...")
    subprocess.run(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, str(REPO_DIR)], check=True)

if str(REPO_DIR) in sys.path:
    sys.path.remove(str(REPO_DIR))
sys.path.insert(0, str(REPO_DIR))

for _mod in [k for k in list(sys.modules) if k == "engine" or k.startswith("engine.")]:
    del sys.modules[_mod]

CONFIG = {{
    "MODE": MODE,
    "NICHE": NICHE,
    "TARGET_PLATFORM": TARGET_PLATFORM,
    "DRIVE_ROOT": DRIVE_ROOT,
    "LLM_BACKEND": LLM_BACKEND,
    "DEEPSEEK_MODEL": DEEPSEEK_MODEL,
    "API_BASE_URL": API_BASE_URL,
    "API_MODEL": API_MODEL,
    "ENABLE_VLM_FRAME_CRITIQUE": ENABLE_VLM_FRAME_CRITIQUE,
    "AUTO_UNASSIGN_ON_FINISH": AUTO_UNASSIGN_ON_FINISH,
    "UNASSIGN_ON_ERROR": UNASSIGN_ON_ERROR,
    "FORCE_RECOMPUTE_CACHE": FORCE_RECOMPUTE_CACHE,
    "EMBED_THRESHOLD_MB": EMBED_THRESHOLD_MB,
    "CONCEPTS_CSV": CONCEPTS_CSV,
    "GREENLIGHT_FRACTION": GREENLIGHT_FRACTION,
    "THUMBNAIL_SURFACE": THUMBNAIL_SURFACE,
    "VIDEO_TITLE": VIDEO_TITLE,
    "VIDEO_PREMISE": VIDEO_PREMISE,
    "OUTCOME_CREATOR_ID": OUTCOME_CREATOR_ID,
    "OUTCOME_WINNER_FILE": OUTCOME_WINNER_FILE,
    "OUTCOME_FLOP_FILE": OUTCOME_FLOP_FILE,
    "OUTCOME_WINNER_VIEWS": OUTCOME_WINNER_VIEWS,
    "OUTCOME_FLOP_VIEWS": OUTCOME_FLOP_VIEWS,
    "OUTCOME_NOTES": OUTCOME_NOTES,
}}

from engine.runner import run_from_colab

run_from_colab(CONFIG)
"""


def build_notebook() -> Path:
    cells = [
        _md_cell(HEADER_MD),
        _code_cell(LAUNCHER_CODE, form=True),
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {
                "name": "Viral_Outlier_Engine_Colab_Pro.ipynb",
                "provenance": [],
            },
        },
        "cells": cells,
    }
    OUT_IPYNB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    return OUT_IPYNB


if __name__ == "__main__":
    path = build_notebook()
    print(f"Generated {path} ({path.stat().st_size / 1024:.1f} KB)")
