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


HEADER_MD = f"""# NeuroLab Studio — Viral Outlier Engine v2.2

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB_BADGE_URL})

**Zero-clutter 1-click launcher (~3 KB) · Calm Studio UI with drag-and-drop uploads · Auto-syncs from GitHub · DeepSeek V4.1 API.**

### 3-Step Quick Start
1. Open Colab's **🔑 Secrets** sidebar, add **`DEEPSEEK_API_KEY`**, and toggle **Notebook access ON** *(CPU runtime works for Covers & Thumbnails + Pre-Shoot Concepts; pick L4/T4 GPU for Video A/B Duel & Niche Calibration)*.
2. Click **▶ Play** below — Google Drive mounts and the clean **NeuroLab Studio** control panel opens inside the cell output.
3. Pick a tab, drop your thumbnails / CSV (or pick any custom Drive folder), and click **▶ Run**.
"""

LAUNCHER_CODE = f"""# @title NeuroLab Studio — Click ▶ Play to Open Control Panel {{ display-mode: "form" }}
import subprocess
import sys
from pathlib import Path

REPO_URL = "{REPO_URL}"
REPO_BRANCH = "{REPO_BRANCH}"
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

# Mount Google Drive in the foreground before opening the interactive Studio panel
try:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive", force_remount=False)
except ImportError:
    pass

from engine.colab_ui import launch_colab_studio

launch_colab_studio()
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
