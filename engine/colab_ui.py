"""Calm, monochrome-first M3X NeuroLab Studio Control Panel for Google Colab Pro.

Replaces the crowded 25-field flat Colab `@param` wall with a clean, single-view
interactive dashboard featuring progressive disclosure across 5 mode tabs, explicit
editable folder paths, drag-and-drop thumbnail/CSV uploads with live previews,
collapsible Advanced Settings, non-blocking live log streaming, and 1-click downloads.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import mimetypes
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .colab_runtime import ensure_drive_layout
from .ranker import discover_drive_pairs
from .thumbnails import IMAGE_EXTENSIONS, THUMBNAIL_SURFACES_2026

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm")

_STARTER_IDEAS_CSV = """idea_id,hook_line,premise,payoff
01,My accountant refused to sign this invoice line,Audit revealed a hidden recurring SaaS billing clause,Showing the exact 3-word cancellation phrase that recovered $4200
02,I deleted 80% of my edit transitions and watch time doubled,Testing calm single-take framing against rapid jump-cuts across 10 uploads,Side-by-side retention graph proving cognitive overload kills hooks
03,Stop using neon borders on dark-mode thumbnails,Eye-tracking test comparing borderless dark frames vs rim-lit silhouettes,Reveal of the exact luminance contrast ring threshold at 168px
04,Why your first 2 seconds lose 40% of mobile scrollers,Comparing spoken intros against silent visual-proof cold opens,Live Frame-0 swap showing +18% 3-second hold rate
05,One hidden setting cuts Colab Pro GPU spend by 70%,Switching preprocessing and API judging off L4 GPU onto CPU runtime,Cost breakdown table comparing 0.07 CU/hr vs 2.0 CU/hr
"""

_DEFAULT_ALLOWED_ROOTS = (Path("/content/drive/MyDrive"), Path("/content"))

_RUN_LOCK = threading.Lock()
_RUN_STATE: Dict[str, Any] = {
    "running": False,
    "done": False,
    "logs": [],
    "outputs": [],
    "error": None,
    "auto_unassign": True,
    "unassign_on_error": True,
    "mode": "",
}


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _safe_json_for_script(obj: Any) -> str:
    raw = json.dumps(_sanitize_json(obj), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _is_safe_user_path(folder: Path, allowed_roots: Optional[Sequence[Path]] = None) -> bool:
    """Checks that target folder resolves within Drive / /content (or explicit test roots)."""
    roots = tuple(allowed_roots) if allowed_roots is not None else _DEFAULT_ALLOWED_ROOTS
    try:
        resolved = folder.resolve()
    except OSError:
        return False
    for r in roots:
        try:
            rr = Path(r).resolve()
            if resolved == rr or rr in resolved.parents:
                return True
        except OSError:
            continue
    return False


def _sanitize_filename(filename: str) -> str:
    raw = str(filename or "").strip()
    if not raw or "/" in raw or "\\" in raw or ".." in raw:
        return ""
    name = Path(raw).name
    if not name or name in (".", "..") or name.startswith("."):
        return ""
    return name


def scan_folder_state(folder_path: str | Path, kind: str = "images") -> Dict[str, Any]:
    """Scans a Drive/local folder and returns compact UI-ready file listings & previews."""
    folder = Path(str(folder_path or "")).expanduser()
    kind_norm = str(kind or "images").strip().lower()
    if not folder.exists() or not folder.is_dir():
        return {
            "exists": False,
            "path": str(folder),
            "kind": kind_norm,
            "count": 0,
            "items": [],
            "pair_count": 0,
            "creator_count": 0,
        }

    if kind_norm == "images":
        from .thumbnails import classify_aspect_ratio, encode_image_data_url, load_image_rgb

        files = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        items: List[Dict[str, Any]] = []
        for p in files[:24]:
            try:
                rgb = load_image_rgb(p)
                h, w = rgb.shape[:2]
                asp = classify_aspect_ratio(w, h)
                preview = encode_image_data_url(rgb, max_side=160, quality=72)
                dims_txt = f"{w}×{h}"
                asp_lbl = asp["aspect_label"]
            except Exception:
                preview = ""
                dims_txt = "—"
                asp_lbl = "?"
            items.append(
                {
                    "name": p.name,
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                    "dims": dims_txt,
                    "aspect_label": asp_lbl,
                    "thumb_data_url": preview,
                }
            )
        return {
            "exists": True,
            "path": str(folder),
            "kind": kind_norm,
            "count": len(files),
            "truncated": len(files) > 24,
            "items": items,
        }

    if kind_norm == "videos":
        files = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        items = [
            {"name": p.name, "size_mb": round(p.stat().st_size / (1024.0 * 1024.0), 2)}
            for p in files[:50]
        ]
        return {
            "exists": True,
            "path": str(folder),
            "kind": kind_norm,
            "count": len(files),
            "items": items,
        }

    if kind_norm == "csv":
        files = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".csv"
        )
        items = []
        for p in files[:30]:
            row_count = 0
            try:
                with open(p, "r", encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        if any(str(v or "").strip() for v in row.values()):
                            row_count += 1
            except Exception:
                row_count = 0
            items.append(
                {
                    "name": p.name,
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                    "row_count": row_count,
                }
            )
        return {
            "exists": True,
            "path": str(folder),
            "kind": kind_norm,
            "count": len(files),
            "items": items,
        }

    if kind_norm == "pairs":
        pairs = discover_drive_pairs(folder)
        creators = sorted({str(p.get("creator_id", "")) for p in pairs if p.get("creator_id")})
        items = [
            {
                "creator_id": str(p.get("creator_id", "")),
                "pair_name": Path(str(p.get("outlier_path", ""))).parent.name,
            }
            for p in pairs[:40]
        ]
        return {
            "exists": True,
            "path": str(folder),
            "kind": kind_norm,
            "count": len(pairs),
            "pair_count": len(pairs),
            "creator_count": len(creators),
            "items": items,
        }

    return {"exists": True, "path": str(folder), "kind": kind_norm, "count": 0, "items": []}


def save_uploaded_file(
    folder_path: str | Path,
    filename: str,
    b64_data: str,
    max_bytes: int = 20 * 1024 * 1024,
) -> Dict[str, Any]:
    """Safely decodes a browser-uploaded base64 file into folder_path via atomic temp replace."""
    safe_name = _sanitize_filename(filename)
    if not safe_name:
        return {"ok": False, "error": f"Invalid filename: {filename!r}"}
    payload = str(b64_data or "")
    if "," in payload and payload.lstrip().startswith("data:"):
        payload = payload.split(",", 1)[1]
    try:
        raw = base64.b64decode(payload, validate=False)
    except Exception as exc:
        return {"ok": False, "error": f"Base64 decode failed: {exc}"}
    if not raw:
        return {"ok": False, "error": "Uploaded file is empty."}
    if len(raw) > max_bytes:
        return {"ok": False, "error": f"File exceeds {max_bytes // (1024 * 1024)} MB upload limit."}

    folder = Path(str(folder_path or "")).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / safe_name
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    except OSError as exc:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "name": safe_name,
        "path": str(dst),
        "size_kb": round(len(raw) / 1024.0, 1),
    }


def delete_folder_file(
    folder_path: str | Path,
    filename: str,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> Dict[str, Any]:
    """Safely deletes a single user file strictly inside allowed Drive/content roots."""
    safe_name = _sanitize_filename(filename)
    if not safe_name or safe_name != str(filename):
        return {"ok": False, "error": f"Unsafe filename rejected: {filename!r}"}
    folder = Path(str(folder_path or "")).expanduser()
    if not _is_safe_user_path(folder, allowed_roots=allowed_roots):
        return {"ok": False, "error": f"Delete rejected outside allowed roots: {folder}"}
    target = folder / safe_name
    try:
        resolved_t = target.resolve()
        if resolved_t.parent != folder.resolve():
            return {"ok": False, "error": "Path traversal rejected."}
        if resolved_t.exists() and resolved_t.is_file():
            resolved_t.unlink()
            return {"ok": True, "deleted": safe_name}
        return {"ok": False, "error": f"File not found: {safe_name}"}
    except OSError as exc:
        return {"ok": False, "error": str(exc)}


def create_starter_concepts_csv(
    folder_path: str | Path,
    filename: str = "ideas.csv",
) -> Dict[str, Any]:
    """Creates a clean starter ideas.csv for Mode 1 Pre-Shoot Concept Killer."""
    safe_name = _sanitize_filename(filename) or "ideas.csv"
    if not safe_name.lower().endswith(".csv"):
        safe_name += ".csv"
    folder = Path(str(folder_path or "")).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / safe_name

    repo_sample = Path(__file__).resolve().parent.parent / "sample_ideas.csv"
    if repo_sample.exists():
        content = repo_sample.read_text(encoding="utf-8")
    else:
        content = _STARTER_IDEAS_CSV
    dst.write_text(content, encoding="utf-8")
    return {"ok": True, "name": safe_name, "path": str(dst), "size_kb": round(dst.stat().st_size / 1024.0, 1)}


def read_output_file_b64(file_path: str | Path, max_bytes: int = 40 * 1024 * 1024) -> Dict[str, Any]:
    """Reads a generated HTML/CSV report for 1-click browser download."""
    p = Path(str(file_path or "")).expanduser()
    if not p.exists() or not p.is_file():
        return {"ok": False, "error": f"File not found: {p}"}
    size = p.stat().st_size
    if size > max_bytes:
        return {"ok": False, "error": f"File ({size / (1024*1024):.1f} MB) exceeds inline download cap; download from Google Drive."}
    mime, _ = mimetypes.guess_type(p.name)
    if p.suffix.lower() == ".html":
        mime = "text/html;charset=utf-8"
    elif p.suffix.lower() == ".csv":
        mime = "text/csv;charset=utf-8"
    return {
        "ok": True,
        "name": p.name,
        "mime": mime or "application/octet-stream",
        "size_mb": round(size / (1024.0 * 1024.0), 2),
        "b64": base64.b64encode(p.read_bytes()).decode("ascii"),
    }


# --- Non-Blocking Background Runner & Live Log Tee ---

class _LogTee(io.TextIOBase):
    """Mirrors stdout/stderr to both real console and _RUN_STATE['logs']."""

    def __init__(self, orig_stream: Any) -> None:
        self._orig = orig_stream
        self._buf = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        try:
            if self._orig is not None:
                self._orig.write(s)
                self._orig.flush()
        except Exception:
            pass
        self._buf += str(s)
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            with _RUN_LOCK:
                logs: List[str] = _RUN_STATE["logs"]
                logs.append(line)
                if len(logs) > 2000:
                    del logs[: len(logs) - 2000]
        return len(s)

    def flush(self) -> None:
        if self._buf:
            with _RUN_LOCK:
                _RUN_STATE["logs"].append(self._buf)
                self._buf = ""
        try:
            if self._orig is not None:
                self._orig.flush()
        except Exception:
            pass


def start_background_run(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Starts run_from_colab in a daemon thread with defer_shutdown=True and live log streaming."""
    from .runner import run_from_colab

    with _RUN_LOCK:
        if _RUN_STATE["running"]:
            return {"ok": False, "error": "A run is already in progress."}
        _RUN_STATE["running"] = True
        _RUN_STATE["done"] = False
        _RUN_STATE["logs"] = [f"[{time.strftime('%H:%M:%S')}] Starting {cfg.get('MODE', '')}..."]
        _RUN_STATE["outputs"] = []
        _RUN_STATE["error"] = None
        _RUN_STATE["auto_unassign"] = bool(cfg.get("AUTO_UNASSIGN_ON_FINISH", True))
        _RUN_STATE["unassign_on_error"] = bool(cfg.get("UNASSIGN_ON_ERROR", True))
        _RUN_STATE["mode"] = str(cfg.get("MODE", ""))

    def _worker() -> None:
        old_out, old_err = sys.stdout, sys.stderr
        tee_out = _LogTee(sys.__stdout__)
        tee_err = _LogTee(sys.__stderr__)
        sys.stdout = tee_out
        sys.stderr = tee_err
        try:
            outs = run_from_colab(cfg, skip_bootstrap=False, defer_shutdown=True)
            out_items = []
            for p in outs:
                try:
                    sz_mb = round(p.stat().st_size / (1024.0 * 1024.0), 2)
                except OSError:
                    sz_mb = 0.0
                out_items.append({"path": str(p), "name": p.name, "size_mb": sz_mb, "ext": p.suffix.lower()})
            tee_out.flush()
            tee_err.flush()
            with _RUN_LOCK:
                _RUN_STATE["outputs"] = out_items
                _RUN_STATE["running"] = False
                _RUN_STATE["done"] = True
        except Exception as exc:
            tee_out.flush()
            tee_err.flush()
            with _RUN_LOCK:
                _RUN_STATE["error"] = f"{type(exc).__name__}: {exc}"
                _RUN_STATE["running"] = False
                _RUN_STATE["done"] = True
        finally:
            sys.stdout = old_out
            sys.stderr = old_err

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return {"ok": True, "mode": str(cfg.get("MODE", ""))}


def poll_background_run(since_idx: int = 0) -> Dict[str, Any]:
    """Returns incremental log lines and current status of the active background run."""
    idx = max(0, int(since_idx or 0))
    with _RUN_LOCK:
        logs = _RUN_STATE["logs"]
        delta = list(logs[idx:])
        return {
            "running": bool(_RUN_STATE["running"]),
            "done": bool(_RUN_STATE["done"]),
            "next_idx": len(logs),
            "logs_delta": delta,
            "outputs": list(_RUN_STATE["outputs"]),
            "error": _RUN_STATE["error"],
            "auto_unassign": bool(_RUN_STATE["auto_unassign"]),
            "unassign_on_error": bool(_RUN_STATE["unassign_on_error"]),
            "mode": str(_RUN_STATE["mode"]),
        }


# --- Calm, Monochrome-First M3X Studio HTML Template ---

_STUDIO_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-m3-theme="dark" data-m3-scheme="neutral" data-m3-motion="expressive">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroLab Studio</title>
<link rel="stylesheet" href="https://m3x.umer.ai/cdn/v1/m3x.min.css">
<style>
:root {
  --nl-bg: #0E1116;
  --nl-surface: #141922;
  --nl-surface-2: #1A202C;
  --nl-border: rgba(255,255,255,0.09);
  --nl-border-strong: rgba(255,255,255,0.18);
  --nl-text: #F1F5F9;
  --nl-muted: #8B95A5;
  --nl-dim: #5F6B7E;
  --nl-primary-bg: #E8ECF2;
  --nl-primary-fg: #0E1116;
  --nl-ok: #6EE7B7;
  --nl-warn: #FCD34D;
  --nl-err: #FCA5A5;
  --nl-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0; background: var(--nl-bg); color: var(--nl-text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  font-size: 13px; line-height: 1.45;
}
.mono { font-family: var(--nl-mono); font-variant-numeric: tabular-nums; }
.studio-shell { max-width: 1020px; margin: 0 auto; padding: 14px 16px 28px; }

/* Header */
.st-header {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 10px 14px; background: var(--nl-surface); border: 1px solid var(--nl-border);
  border-radius: 12px; margin-bottom: 12px; flex-wrap: wrap;
}
.st-brand { display: flex; align-items: center; gap: 10px; }
.st-title { font-size: 15px; font-weight: 600; letter-spacing: -0.01em; margin: 0; color: var(--nl-text); }
.st-pill {
  display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px;
  border-radius: 999px; font-size: 11px; color: var(--nl-muted);
  background: var(--nl-surface-2); border: 1px solid var(--nl-border);
}
.st-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--nl-ok); }
.st-dot.warn { background: var(--nl-warn); }
.st-header-right { display: flex; align-items: center; gap: 8px; }

/* Quiet Buttons */
.btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  padding: 7px 12px; border-radius: 8px; font-size: 12.5px; font-weight: 500;
  cursor: pointer; border: 1px solid var(--nl-border); background: var(--nl-surface-2);
  color: var(--nl-text); transition: border-color .15s, background .15s, opacity .15s;
  white-space: nowrap;
}
.btn:hover { border-color: var(--nl-border-strong); background: #202735; }
.btn:disabled { opacity: 0.45; cursor: not-allowed; }
.btn-primary {
  background: var(--nl-primary-bg); color: var(--nl-primary-fg);
  border-color: var(--nl-primary-bg); font-weight: 600; padding: 8px 18px;
}
.btn-primary:hover { background: #FFFFFF; border-color: #FFFFFF; }
.btn-ghost { background: transparent; border-color: var(--nl-border); color: var(--nl-muted); }
.btn-ghost:hover { color: var(--nl-text); border-color: var(--nl-border-strong); }
.btn-sm { padding: 5px 10px; font-size: 11.5px; }

/* Tabs */
.m3-tabs { background: transparent; }
.m3-tabs__tablist {
  background: var(--nl-surface); border: 1px solid var(--nl-border);
  border-radius: 10px; padding: 4px; gap: 2px; margin-bottom: 12px;
  overflow-x: auto; display: flex;
}
.m3-tabs__tab {
  color: var(--nl-muted); border-radius: 7px; font-size: 12.5px; font-weight: 500;
  padding: 7px 13px; background: transparent; border: none; cursor: pointer;
  white-space: nowrap; transition: background .15s, color .15s;
}
.m3-tabs__tab:hover { color: var(--nl-text); background: rgba(255,255,255,0.04); }
.m3-tabs__tab.is-active, .m3-tabs__tab.active {
  color: var(--nl-text); background: var(--nl-surface-2);
  box-shadow: inset 0 0 0 1px var(--nl-border-strong);
}
.m3-tabs__indicator { display: none; }

/* Cards & Fields */
.panel-card {
  background: var(--nl-surface); border: 1px solid var(--nl-border);
  border-radius: 12px; padding: 16px; margin-bottom: 12px;
}
.field-label { display: block; font-size: 11px; font-weight: 500; color: var(--nl-muted); margin-bottom: 5px; letter-spacing: 0.02em; }
.field-input, .field-select {
  width: 100%; background: var(--nl-bg); color: var(--nl-text);
  border: 1px solid var(--nl-border); border-radius: 8px; padding: 8px 10px;
  font-size: 12.5px; outline: none; transition: border-color .15s;
}
.field-input:focus, .field-select:focus { border-color: var(--nl-border-strong); }
.field-input::placeholder { color: var(--nl-dim); }
.row-path { display: grid; grid-template-columns: 1fr auto auto; gap: 8px; align-items: end; margin-bottom: 12px; }
.grid-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-bottom: 12px; }
.grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 12px; }
.hint { font-size: 11.5px; color: var(--nl-dim); margin: 4px 0 0; }

/* Dropzone & Preview Strip */
.dropzone {
  border: 1px dashed var(--nl-border-strong); border-radius: 10px;
  padding: 18px 14px; text-align: center; cursor: pointer;
  background: rgba(255,255,255,0.015); transition: background .15s, border-color .15s;
  margin-bottom: 12px;
}
.dropzone:hover, .dropzone.drag-over {
  background: rgba(255,255,255,0.04); border-color: #CBD5E1;
}
.dz-title { font-size: 13px; font-weight: 500; color: var(--nl-text); }
.dz-sub { font-size: 11.5px; color: var(--nl-muted); margin-top: 3px; }
.preview-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(126px, 1fr));
  gap: 8px; margin-bottom: 12px;
}
.prev-tile {
  position: relative; background: var(--nl-bg); border: 1px solid var(--nl-border);
  border-radius: 8px; padding: 5px; overflow: hidden;
}
.prev-img-box {
  width: 100%; height: 74px; display: flex; align-items: center; justify-content: center;
  background: #090C10; border-radius: 5px; overflow: hidden; margin-bottom: 4px;
}
.prev-img-box img { max-width: 100%; max-height: 100%; object-fit: contain; display: block; }
.prev-name { font-size: 10.5px; color: var(--nl-text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.prev-meta { font-size: 10px; color: var(--nl-muted); font-family: var(--nl-mono); }
.prev-del {
  position: absolute; top: 7px; right: 7px; width: 20px; height: 20px;
  border-radius: 50%; border: 1px solid rgba(255,255,255,0.22);
  background: rgba(14,17,22,0.86); color: var(--nl-text); font-size: 12px;
  line-height: 18px; text-align: center; cursor: pointer; padding: 0;
}
.prev-del:hover { background: #3B1A1E; border-color: #FCA5A5; color: #FCA5A5; }
.file-list { display: flex; flex-direction: column; gap: 6px; margin-bottom: 12px; }
.file-row {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 7px 10px; border-radius: 8px; background: var(--nl-bg);
  border: 1px solid var(--nl-border); font-size: 12px;
}

/* Collapsible details & Advanced drawer */
details.quiet-details {
  border-top: 1px solid var(--nl-border); padding-top: 10px; margin-top: 6px;
}
details.quiet-details > summary {
  cursor: pointer; font-size: 12px; color: var(--nl-muted); font-weight: 500;
  list-style: none; user-select: none; margin-bottom: 8px;
}
details.quiet-details > summary:hover { color: var(--nl-text); }
.check-grid { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 8px; }
.check-item { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--nl-muted); cursor: pointer; }

/* Action Footer */
.action-bar {
  display: grid; grid-template-columns: 1fr auto auto; gap: 10px; align-items: end;
  padding: 12px 14px; background: var(--nl-surface); border: 1px solid var(--nl-border);
  border-radius: 12px;
}

/* Run Log & Outputs */
#run-log {
  margin: 8px 0 0; padding: 10px 12px; background: #090C10;
  border: 1px solid var(--nl-border); border-radius: 8px;
  color: #CBD5E1; font-family: var(--nl-mono); font-size: 11.5px;
  line-height: 1.5; max-height: 240px; overflow-y: auto; white-space: pre-wrap; word-break: break-word;
}
.out-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.shutdown-bar {
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  margin-top: 10px; padding: 9px 12px; border-radius: 8px;
  background: var(--nl-surface-2); border: 1px solid var(--nl-border-strong);
  font-size: 12px; color: var(--nl-muted);
}
.toast-msg {
  position: fixed; bottom: 16px; right: 16px; padding: 8px 13px; border-radius: 8px;
  background: #1F2633; color: var(--nl-text); border: 1px solid var(--nl-border-strong);
  font-size: 12px; box-shadow: 0 8px 24px rgba(0,0,0,0.4); z-index: 999; display: none;
}

@media (max-width: 720px) {
  .grid-2, .grid-3, .row-path, .action-bar { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<div class="studio-shell">
  <header class="st-header">
    <div class="st-brand">
      <h1 class="st-title">NeuroLab Studio</h1>
      <span class="st-pill" id="hw-pill">CPU</span>
      <span class="st-pill" id="drive-pill"><span class="st-dot" id="drive-dot"></span><span id="drive-txt">Drive ready</span></span>
    </div>
    <div class="st-header-right">
      <button type="button" class="btn btn-ghost btn-sm" id="btn-toggle-settings">Settings</button>
    </div>
  </header>

  <div class="m3-tabs" id="studio-tabs">
    <div class="m3-tabs__tablist" role="tablist" aria-label="NeuroLab workflow modes">
      <button type="button" id="tab-thumbnails" class="m3-tabs__tab is-active active" role="tab" aria-selected="true" aria-controls="panel-thumbnails" data-mode="THUMBNAIL_AB_DUEL" data-tab="thumbnails" tabindex="0">Covers &amp; Thumbnails</button>
      <button type="button" id="tab-concepts" class="m3-tabs__tab" role="tab" aria-selected="false" aria-controls="panel-concepts" data-mode="PRE_SHOOT_CONCEPT_KILLER" data-tab="concepts" tabindex="-1">Pre-Shoot Concepts</button>
      <button type="button" id="tab-inbox" class="m3-tabs__tab" role="tab" aria-selected="false" aria-controls="panel-inbox" data-mode="ANALYZE_INBOX_AB_DUEL" data-tab="inbox" tabindex="-1">Video A/B Duel</button>
      <button type="button" id="tab-pairs" class="m3-tabs__tab" role="tab" aria-selected="false" aria-controls="panel-pairs" data-mode="CALIBRATE_NICHE_PAIRS" data-tab="pairs" tabindex="-1">Calibrate Niche</button>
      <button type="button" id="tab-outcome" class="m3-tabs__tab" role="tab" aria-selected="false" aria-controls="panel-outcome" data-mode="LOG_REAL_OUTCOME" data-tab="outcome" tabindex="-1">Log Real Outcome</button>
      <span class="m3-tabs__indicator" aria-hidden="true"></span>
    </div>

    <div class="m3-tabs__panels">
      <!-- MODE 5: COVERS & THUMBNAILS (DEFAULT) -->
      <section id="panel-thumbnails" class="m3-tabs__panel panel-card" role="tabpanel" aria-labelledby="tab-thumbnails">
        <div class="row-path">
          <div>
            <label class="field-label" for="input-thumbnails-dir">Thumbnails Folder (Google Drive or custom path)</label>
            <input class="field-input mono" id="input-thumbnails-dir" type="text" placeholder="/content/drive/MyDrive/NeuroLab/thumbnails">
          </div>
          <button type="button" class="btn" id="btn-scan-thumbs">Scan</button>
          <span class="st-pill mono" id="thumb-count-pill">0 images</span>
        </div>

        <div class="dropzone" id="thumb-dropzone" role="button" tabindex="0" aria-label="Drop or click to upload cover images">
          <div class="dz-title">Drop thumbnail / cover images here, or click to browse</div>
          <div class="dz-sub">PNG, JPG, WebP · any aspect ratio (16:9, 9:16, 4:5, 1.91:1, 1:1, 2:3) · saved directly to folder above</div>
          <input type="file" id="thumb-file-input" multiple accept="image/*" hidden>
        </div>
        <div class="hint" id="thumb-upload-status" style="margin:-6px 0 10px;"></div>
        <div class="preview-grid" id="thumb-preview-grid"></div>

        <div class="grid-2">
          <div>
            <label class="field-label" for="input-thumb-surface">Target Surface / Aspect</label>
            <select class="field-select" id="input-thumb-surface"></select>
          </div>
          <div>
            <label class="field-label" for="input-video-title">Headline / Title (optional)</label>
            <input class="field-input" id="input-video-title" type="text" placeholder="Used for curiosity gap &amp; redundancy check">
          </div>
        </div>
        <div>
          <label class="field-label" for="input-video-premise">Content Premise (optional)</label>
          <input class="field-input" id="input-video-premise" type="text" placeholder="1 short line describing what the video/article actually delivers">
        </div>

        <details class="quiet-details" id="competitors-details">
          <summary>Optional: Compare against rival covers for Feed Pop-Out</summary>
          <div class="row-path">
            <div>
              <label class="field-label" for="input-competitors-dir">Competitors Folder</label>
              <input class="field-input mono" id="input-competitors-dir" type="text" placeholder="/content/drive/MyDrive/NeuroLab/thumbnails/competitors">
            </div>
            <button type="button" class="btn btn-sm" id="btn-scan-comps">Scan</button>
            <span class="st-pill mono" id="comp-count-pill">0 rivals</span>
          </div>
          <div class="dropzone" id="comp-dropzone" role="button" tabindex="0" style="padding:12px;">
            <div class="dz-title" style="font-size:12px;">Drop 3–8 rival covers here, or click to browse</div>
            <input type="file" id="comp-file-input" multiple accept="image/*" hidden>
          </div>
          <div class="preview-grid" id="comp-preview-grid"></div>
        </details>
      </section>

      <!-- MODE 1: PRE-SHOOT CONCEPTS -->
      <section id="panel-concepts" class="m3-tabs__panel panel-card" role="tabpanel" aria-labelledby="tab-concepts" hidden>
        <div class="grid-2">
          <div>
            <label class="field-label" for="input-concepts-dir">Concepts Folder</label>
            <input class="field-input mono" id="input-concepts-dir" type="text">
          </div>
          <div style="display:grid;grid-template-columns:1fr auto;gap:8px;align-items:end;">
            <div>
              <label class="field-label" for="input-concepts-csv">CSV Filename</label>
              <input class="field-input mono" id="input-concepts-csv" type="text" value="ideas.csv">
            </div>
            <button type="button" class="btn" id="btn-scan-concepts">Scan</button>
          </div>
        </div>
        <div class="dropzone" id="csv-dropzone" role="button" tabindex="0">
          <div class="dz-title">Drop ideas.csv here, or click to browse</div>
          <div class="dz-sub">Required columns: idea_id, hook_line, premise, payoff</div>
          <input type="file" id="csv-file-input" accept=".csv,text/csv" hidden>
        </div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:10px;">
          <button type="button" class="btn btn-sm" id="btn-create-csv">Create Starter ideas.csv</button>
          <span class="hint" id="concepts-status" style="margin:0;"></span>
        </div>
        <div style="max-width:240px;">
          <label class="field-label" for="input-greenlight-frac">Greenlight Top Fraction</label>
          <input class="field-input mono" id="input-greenlight-frac" type="number" step="0.05" min="0.05" max="0.50" value="0.15">
        </div>
      </section>

      <!-- MODE 2: VIDEO A/B DUEL -->
      <section id="panel-inbox" class="m3-tabs__panel panel-card" role="tabpanel" aria-labelledby="tab-inbox" hidden>
        <div class="row-path">
          <div>
            <label class="field-label" for="input-inbox-dir">Video Inbox Folder</label>
            <input class="field-input mono" id="input-inbox-dir" type="text">
          </div>
          <button type="button" class="btn" id="btn-scan-inbox">Scan</button>
          <span class="st-pill mono" id="inbox-count-pill">0 videos</span>
        </div>
        <div class="file-list" id="inbox-file-list"></div>
        <div class="grid-2" style="margin-bottom:0;">
          <div>
            <label class="field-label" for="input-target-platform">Target Vertical Platform</label>
            <select class="field-select" id="input-target-platform">
              <option value="UNIVERSAL">UNIVERSAL (TT + IG + YT)</option>
              <option value="TIKTOK">TIKTOK</option>
              <option value="IG_REELS">IG_REELS</option>
              <option value="YT_SHORTS">YT_SHORTS</option>
            </select>
          </div>
          <div style="display:flex;align-items:end;">
            <p class="hint" id="gpu-hint">Video mode uses L4 or T4 GPU (drop 1–3 .mp4/.mov files into inbox above).</p>
          </div>
        </div>
      </section>

      <!-- MODE 3: CALIBRATE NICHE -->
      <section id="panel-pairs" class="m3-tabs__panel panel-card" role="tabpanel" aria-labelledby="tab-pairs" hidden>
        <div class="row-path">
          <div>
            <label class="field-label" for="input-pairs-dir">Matched Pairs Folder</label>
            <input class="field-input mono" id="input-pairs-dir" type="text">
          </div>
          <button type="button" class="btn" id="btn-scan-pairs">Scan</button>
          <span class="st-pill mono" id="pairs-count-pill">0 pairs</span>
        </div>
        <div class="file-row" id="pairs-summary">No pairs scanned yet.</div>
        <p class="hint">Structure: <span class="mono">pairs/&lt;creator_id&gt;/pair_01/outlier.mp4 + flop.mp4</span> (add 4+ matched pairs).</p>
      </section>

      <!-- MODE 4: LOG REAL OUTCOME -->
      <section id="panel-outcome" class="m3-tabs__panel panel-card" role="tabpanel" aria-labelledby="tab-outcome" hidden>
        <div class="grid-2">
          <div>
            <label class="field-label" for="input-outcome-inbox-dir">Inbox Folder (synced)</label>
            <input class="field-input mono" id="input-outcome-inbox-dir" type="text">
          </div>
          <div>
            <label class="field-label" for="input-outcome-creator">Creator ID</label>
            <input class="field-input" id="input-outcome-creator" type="text" value="SELF_USER">
          </div>
        </div>
        <div class="grid-2">
          <div>
            <label class="field-label" for="input-outcome-winner">Winner Filename</label>
            <input class="field-input mono" id="input-outcome-winner" type="text" value="hook_B.mp4">
          </div>
          <div>
            <label class="field-label" for="input-outcome-flop">Flop Filename</label>
            <input class="field-input mono" id="input-outcome-flop" type="text" value="hook_A.mp4">
          </div>
        </div>
        <div class="grid-2">
          <div>
            <label class="field-label" for="input-outcome-win-views">Winner Views</label>
            <input class="field-input mono" id="input-outcome-win-views" type="number" value="85000">
          </div>
          <div>
            <label class="field-label" for="input-outcome-flop-views">Flop Views</label>
            <input class="field-input mono" id="input-outcome-flop-views" type="number" value="4200">
          </div>
        </div>
        <div>
          <label class="field-label" for="input-outcome-notes">Notes</label>
          <input class="field-input" id="input-outcome-notes" type="text" value="Stronger Frame-0 clarity and delayed payoff">
        </div>
      </section>
    </div>
  </div>

  <!-- COLLAPSIBLE ADVANCED SETTINGS (HIDDEN BY DEFAULT) -->
  <section class="panel-card" id="advanced-panel" hidden>
    <div style="font-size:11.5px;font-weight:600;color:var(--nl-muted);text-transform:uppercase;letter-spacing:0.04em;margin-bottom:10px;">Advanced Settings</div>
    <div class="grid-3">
      <div>
        <label class="field-label" for="input-drive-root">Drive Root</label>
        <input class="field-input mono" id="input-drive-root" type="text">
      </div>
      <div>
        <label class="field-label" for="input-llm-backend">LLM Backend</label>
        <select class="field-select" id="input-llm-backend">
          <option value="DEEPSEEK_OFFICIAL_API">DEEPSEEK_OFFICIAL_API</option>
          <option value="LOCAL_QWEN3_COLAB">LOCAL_QWEN3_COLAB</option>
          <option value="OPENAI_COMPAT_API">OPENAI_COMPAT_API</option>
        </select>
      </div>
      <div>
        <label class="field-label" for="input-deepseek-model">DeepSeek Model</label>
        <select class="field-select" id="input-deepseek-model">
          <option value="deepseek-flash">deepseek-flash (Vision + Fast)</option>
          <option value="deepseek-v4-pro">deepseek-v4-pro</option>
        </select>
      </div>
    </div>
    <div class="grid-2" id="custom-api-fields" hidden>
      <div>
        <label class="field-label" for="input-api-base-url">OpenAI-Compat Base URL</label>
        <input class="field-input mono" id="input-api-base-url" type="text" value="https://openrouter.ai/api/v1">
      </div>
      <div>
        <label class="field-label" for="input-api-model">Custom API Model</label>
        <input class="field-input mono" id="input-api-model" type="text" value="qwen/qwen3-8b">
      </div>
    </div>
    <div style="max-width:200px;margin-bottom:8px;">
      <label class="field-label" for="input-embed-mb">HTML Embed Limit (MB)</label>
      <input class="field-input mono" id="input-embed-mb" type="number" step="1" value="28">
    </div>
    <div class="check-grid">
      <label class="check-item"><input type="checkbox" id="input-enable-vlm" checked> Frame-0 / End VLM Critique</label>
      <label class="check-item"><input type="checkbox" id="input-auto-unassign" checked> Auto-disconnect VM when finished</label>
      <label class="check-item"><input type="checkbox" id="input-unassign-error" checked> Disconnect VM on error</label>
      <label class="check-item"><input type="checkbox" id="input-force-recompute"> Force recompute cache</label>
    </div>
  </section>

  <!-- MINIMAL ACTION FOOTER -->
  <div class="action-bar">
    <div>
      <label class="field-label" for="input-niche">Niche / Audience</label>
      <input class="field-input" id="input-niche" type="text" value="tech &amp; AI creators">
    </div>
    <button type="button" class="btn btn-primary" id="btn-run">▶ Run Covers &amp; Thumbnails</button>
    <button type="button" class="btn btn-ghost" id="btn-shutdown-now">Disconnect VM</button>
  </div>

  <!-- LIVE CONSOLE & OUTPUTS (HIDDEN UNTIL FIRST RUN) -->
  <section class="panel-card" id="run-panel" hidden style="margin-top:12px;">
    <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
      <span style="font-size:12px;font-weight:600;color:var(--nl-text);" id="run-status-text">Idle</span>
      <span class="mono" style="font-size:11px;color:var(--nl-dim);" id="run-mode-pill"></span>
    </div>
    <pre id="run-log"></pre>
    <div id="outputs-card" hidden>
      <div class="field-label" style="margin-top:10px;">Generated Reports &amp; Files (verified on Drive)</div>
      <div class="out-row" id="outputs-row"></div>
    </div>
    <div class="shutdown-bar" id="shutdown-banner" hidden>
      <span id="shutdown-text">Disconnecting VM in 15s to save Colab compute units...</span>
      <button type="button" class="btn btn-sm" id="btn-cancel-shutdown">Keep Runtime Alive</button>
    </div>
  </section>
</div>

<div class="toast-msg" id="studio-toast"></div>
<script id="studio-state" type="application/json">__STATE_JSON__</script>
<script src="https://m3x.umer.ai/cdn/v1/m3x.min.js"></script>
<script>
(() => {
  'use strict';
  const STATE = JSON.parse(document.getElementById('studio-state').textContent || '{}');
  const IN_COLAB = Boolean(window.google && window.google.colab && window.google.colab.kernel);

  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }
  function toast(msg) {
    const el = document.getElementById('studio-toast');
    el.textContent = String(msg || '');
    el.style.display = 'block';
    clearTimeout(toast._t);
    toast._t = setTimeout(() => { el.style.display = 'none'; }, 3200);
  }
  if (window.M3X) { try { window.M3X.initTheme(); } catch (_e) {} }

  async function callPy(fnName, args) {
    if (!IN_COLAB) {
      toast('Preview mode — open inside Google Colab to run live Drive actions.');
      return { ok: false, offline: true };
    }
    const res = await window.google.colab.kernel.invokeFunction(fnName, args || [], {});
    const data = res && res.data ? res.data : {};
    if (data['application/json'] !== undefined) {
      return typeof data['application/json'] === 'string'
        ? JSON.parse(data['application/json'])
        : data['application/json'];
    }
    if (data['text/plain']) {
      try { return JSON.parse(String(data['text/plain']).replace(/^'|'$/g, '')); } catch (_e) {}
    }
    return { ok: true };
  }

  // Initial state hydration
  const dirs = STATE.dirs || {};
  const hw = STATE.hardware || {};
  const hwLabel = hw.has_cuda ? `${hw.gpu_name || 'GPU'} (${hw.vram_gb || 0} GB)` : 'CPU runtime';
  document.getElementById('hw-pill').textContent = hwLabel;
  document.getElementById('drive-txt').textContent = STATE.drive_ready ? 'Drive mounted' : 'Local preview';
  document.getElementById('drive-dot').classList.toggle('warn', !STATE.drive_ready);
  if (hw.has_cuda) {
    document.getElementById('gpu-hint').textContent = `GPU ready (${hwLabel}) — drop 1–3 .mp4/.mov files into inbox above.`;
  }

  document.getElementById('input-drive-root').value = dirs.root || '/content/drive/MyDrive/NeuroLab';
  document.getElementById('input-thumbnails-dir').value = dirs.thumbnails || '/content/drive/MyDrive/NeuroLab/thumbnails';
  document.getElementById('input-competitors-dir').value = dirs.thumbnails_competitors || '/content/drive/MyDrive/NeuroLab/thumbnails/competitors';
  document.getElementById('input-concepts-dir').value = dirs.concepts || '/content/drive/MyDrive/NeuroLab/concepts';
  document.getElementById('input-inbox-dir').value = dirs.inbox || '/content/drive/MyDrive/NeuroLab/inbox';
  document.getElementById('input-outcome-inbox-dir').value = dirs.inbox || '/content/drive/MyDrive/NeuroLab/inbox';
  document.getElementById('input-pairs-dir').value = dirs.pairs || '/content/drive/MyDrive/NeuroLab/pairs';

  // Sync Inbox <-> Outcome Inbox inputs
  document.getElementById('input-inbox-dir').addEventListener('input', e => {
    document.getElementById('input-outcome-inbox-dir').value = e.target.value;
  });
  document.getElementById('input-outcome-inbox-dir').addEventListener('input', e => {
    document.getElementById('input-inbox-dir').value = e.target.value;
  });

  // Populate Surface select
  const surfaces = STATE.surfaces || {};
  const surfSel = document.getElementById('input-thumb-surface');
  surfSel.innerHTML = Object.keys(surfaces).map(k =>
    `<option value="${esc(k)}">${esc(surfaces[k] || k)}</option>`
  ).join('');
  surfSel.value = 'AUTO_UNIVERSAL';

  // Tab switching & Run label
  const RUN_LABELS = {
    THUMBNAIL_AB_DUEL: '▶ Run Covers & Thumbnails',
    PRE_SHOOT_CONCEPT_KILLER: '▶ Run Concept Killer',
    ANALYZE_INBOX_AB_DUEL: '▶ Run Video A/B Duel',
    CALIBRATE_NICHE_PAIRS: '▶ Run Niche Calibration',
    LOG_REAL_OUTCOME: '▶ Log Outcome & Refit',
  };
  let activeMode = 'THUMBNAIL_AB_DUEL';

  function switchTab(tabKey) {
    document.querySelectorAll('#studio-tabs [data-tab]').forEach(btn => {
      const on = btn.dataset.tab === tabKey;
      btn.classList.toggle('is-active', on);
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-selected', on ? 'true' : 'false');
      btn.tabIndex = on ? 0 : -1;
      if (on) activeMode = btn.dataset.mode || activeMode;
    });
    ['thumbnails', 'concepts', 'inbox', 'pairs', 'outcome'].forEach(k => {
      const p = document.getElementById('panel-' + k);
      if (p) p.hidden = (k !== tabKey);
    });
    document.getElementById('btn-run').textContent = RUN_LABELS[activeMode] || '▶ Run';
  }
  const tabHost = document.getElementById('studio-tabs');
  tabHost.addEventListener('m3:tabs-change', e => {
    const k = e.detail && e.detail.tab && e.detail.tab.dataset ? e.detail.tab.dataset.tab : null;
    if (k) switchTab(k);
  });
  tabHost.querySelectorAll('[data-tab]').forEach(btn =>
    btn.addEventListener('click', e => switchTab(e.currentTarget.dataset.tab))
  );

  // Collapsible Settings Drawer
  const advPanel = document.getElementById('advanced-panel');
  document.getElementById('btn-toggle-settings').addEventListener('click', () => {
    advPanel.hidden = !advPanel.hidden;
  });
  document.getElementById('input-llm-backend').addEventListener('change', e => {
    document.getElementById('custom-api-fields').hidden = (e.target.value !== 'OPENAI_COMPAT_API');
  });

  // Renderers for Folder Scans
  function renderImageGrid(gridId, countId, scan, folderInputId, onAfterDelete) {
    const items = (scan && scan.items) || [];
    const cnt = scan && typeof scan.count === 'number' ? scan.count : items.length;
    document.getElementById(countId).textContent = `${cnt} ${countId === 'comp-count-pill' ? 'rivals' : 'images'}`;
    const grid = document.getElementById(gridId);
    if (!items.length) {
      grid.innerHTML = '';
      return;
    }
    grid.innerHTML = items.map(it =>
      `<div class="prev-tile">` +
      `<button type="button" class="prev-del" data-del="${esc(it.name)}" title="Remove from folder">×</button>` +
      `<div class="prev-img-box">${it.thumb_data_url ? `<img src="${esc(it.thumb_data_url)}" alt="${esc(it.name)}">` : '<span class="hint">No preview</span>'}</div>` +
      `<div class="prev-name" title="${esc(it.name)}">${esc(it.name)}</div>` +
      `<div class="prev-meta">${esc(it.aspect_label || '')} · ${esc(it.dims || '')}</div>` +
      `</div>`
    ).join('');
    grid.querySelectorAll('[data-del]').forEach(btn => btn.addEventListener('click', async e => {
      const name = e.currentTarget.dataset.del;
      const folder = document.getElementById(folderInputId).value.trim();
      const resp = await callPy('neurolab.delete_file', [folder, name]);
      if (resp && resp.ok) {
        toast(`Removed ${name}`);
        onAfterDelete();
      } else if (resp && resp.error) {
        toast(resp.error);
      }
    }));
  }

  function renderInboxList(scan) {
    const items = (scan && scan.items) || [];
    document.getElementById('inbox-count-pill').textContent = `${scan ? scan.count || 0 : 0} videos`;
    const box = document.getElementById('inbox-file-list');
    box.innerHTML = items.length
      ? items.map(it => `<div class="file-row"><span class="mono">${esc(it.name)}</span><span class="hint">${esc(it.size_mb)} MB</span></div>`).join('')
      : '<div class="file-row"><span class="hint">No videos found in this folder yet.</span></div>';
  }

  function renderConceptsStatus(scan) {
    const items = (scan && scan.items) || [];
    const target = document.getElementById('input-concepts-csv').value.trim();
    const hit = items.find(x => x.name === target);
    document.getElementById('concepts-status').textContent = hit
      ? `Found ${hit.name} (${hit.row_count} ideas, ${hit.size_kb} KB)`
      : (items.length ? `${items.length} CSV file(s) found (${items.map(x => x.name).join(', ')})` : 'No ideas.csv found yet.');
  }

  function renderPairsStatus(scan) {
    const pc = scan ? (scan.pair_count || scan.count || 0) : 0;
    const cc = scan ? (scan.creator_count || 0) : 0;
    document.getElementById('pairs-count-pill').textContent = `${pc} pairs`;
    document.getElementById('pairs-summary').textContent = pc > 0
      ? `Detected ${pc} matched pair(s) across ${cc} creator(s).`
      : 'No matched pairs found yet — add 4+ outlier/flop pairs.';
  }

  // Initial scan hydration from Python
  const initScans = STATE.scans || {};
  renderImageGrid('thumb-preview-grid', 'thumb-count-pill', initScans.thumbnails, 'input-thumbnails-dir', scanThumbs);
  renderImageGrid('comp-preview-grid', 'comp-count-pill', initScans.competitors, 'input-competitors-dir', scanComps);
  renderInboxList(initScans.inbox);
  renderConceptsStatus(initScans.concepts);
  renderPairsStatus(initScans.pairs);

  async function scanThumbs() {
    const r = await callPy('neurolab.scan_folder', [document.getElementById('input-thumbnails-dir').value.trim(), 'images']);
    if (r && !r.offline) renderImageGrid('thumb-preview-grid', 'thumb-count-pill', r, 'input-thumbnails-dir', scanThumbs);
  }
  async function scanComps() {
    const r = await callPy('neurolab.scan_folder', [document.getElementById('input-competitors-dir').value.trim(), 'images']);
    if (r && !r.offline) renderImageGrid('comp-preview-grid', 'comp-count-pill', r, 'input-competitors-dir', scanComps);
  }
  async function scanInbox() {
    const r = await callPy('neurolab.scan_folder', [document.getElementById('input-inbox-dir').value.trim(), 'videos']);
    if (r && !r.offline) renderInboxList(r);
  }
  async function scanConcepts() {
    const r = await callPy('neurolab.scan_folder', [document.getElementById('input-concepts-dir').value.trim(), 'csv']);
    if (r && !r.offline) renderConceptsStatus(r);
  }
  async function scanPairs() {
    const r = await callPy('neurolab.scan_folder', [document.getElementById('input-pairs-dir').value.trim(), 'pairs']);
    if (r && !r.offline) renderPairsStatus(r);
  }

  document.getElementById('btn-scan-thumbs').addEventListener('click', scanThumbs);
  document.getElementById('btn-scan-comps').addEventListener('click', scanComps);
  document.getElementById('btn-scan-inbox').addEventListener('click', scanInbox);
  document.getElementById('btn-scan-concepts').addEventListener('click', scanConcepts);
  document.getElementById('btn-scan-pairs').addEventListener('click', scanPairs);

  // Drag & Drop Upload Wiring
  function readFileAsBase64(file) {
    return new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => resolve(String(fr.result || ''));
      fr.onerror = () => reject(new Error('Failed to read ' + file.name));
      fr.readAsDataURL(file);
    });
  }
  async function uploadFilesTo(files, folderInputId, statusId, afterFn) {
    if (!files || !files.length) return;
    const folder = document.getElementById(folderInputId).value.trim();
    const st = statusId ? document.getElementById(statusId) : null;
    let okCount = 0;
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      if (st) st.textContent = `Uploading ${i + 1}/${files.length}: ${f.name}...`;
      const b64 = await readFileAsBase64(f);
      const resp = await callPy('neurolab.upload_file', [folder, f.name, b64]);
      if (resp && resp.ok) okCount++;
      else if (resp && resp.offline) { if (st) st.textContent = 'Preview mode (upload works live in Colab).'; return; }
      else if (resp && resp.error) toast(`${f.name}: ${resp.error}`);
    }
    if (st) st.textContent = okCount ? `Uploaded ${okCount}/${files.length} file(s) to ${folder}.` : '';
    if (okCount) afterFn();
  }
  function bindDropzone(dzId, inputId, folderInputId, statusId, afterFn) {
    const dz = document.getElementById(dzId);
    const inp = document.getElementById(inputId);
    dz.addEventListener('click', () => inp.click());
    dz.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); inp.click(); } });
    dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag-over'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('drag-over'));
    dz.addEventListener('drop', e => {
      e.preventDefault(); dz.classList.remove('drag-over');
      uploadFilesTo(Array.from(e.dataTransfer.files || []), folderInputId, statusId, afterFn);
    });
    inp.addEventListener('change', () => {
      uploadFilesTo(Array.from(inp.files || []), folderInputId, statusId, afterFn);
      inp.value = '';
    });
  }
  bindDropzone('thumb-dropzone', 'thumb-file-input', 'input-thumbnails-dir', 'thumb-upload-status', scanThumbs);
  bindDropzone('comp-dropzone', 'comp-file-input', 'input-competitors-dir', '', scanComps);
  bindDropzone('csv-dropzone', 'csv-file-input', 'input-concepts-dir', 'concepts-status', scanConcepts);

  document.getElementById('btn-create-csv').addEventListener('click', async () => {
    const dir = document.getElementById('input-concepts-dir').value.trim();
    const fn = document.getElementById('input-concepts-csv').value.trim() || 'ideas.csv';
    const r = await callPy('neurolab.create_starter_csv', [dir, fn]);
    if (r && r.ok) { toast(`Created ${r.name}`); scanConcepts(); }
    else if (r && r.error) toast(r.error);
  });

  // Config Collector & Non-Blocking Runner
  function collectConfig() {
    return {
      MODE: activeMode,
      NICHE: document.getElementById('input-niche').value.trim() || 'tech & AI creators',
      TARGET_PLATFORM: document.getElementById('input-target-platform').value,
      DRIVE_ROOT: document.getElementById('input-drive-root').value.trim(),
      LLM_BACKEND: document.getElementById('input-llm-backend').value,
      DEEPSEEK_MODEL: document.getElementById('input-deepseek-model').value,
      API_BASE_URL: document.getElementById('input-api-base-url').value.trim(),
      API_MODEL: document.getElementById('input-api-model').value.trim(),
      ENABLE_VLM_FRAME_CRITIQUE: document.getElementById('input-enable-vlm').checked,
      AUTO_UNASSIGN_ON_FINISH: document.getElementById('input-auto-unassign').checked,
      UNASSIGN_ON_ERROR: document.getElementById('input-unassign-error').checked,
      FORCE_RECOMPUTE_CACHE: document.getElementById('input-force-recompute').checked,
      EMBED_THRESHOLD_MB: parseFloat(document.getElementById('input-embed-mb').value || '28'),
      CONCEPTS_CSV: document.getElementById('input-concepts-csv').value.trim() || 'ideas.csv',
      GREENLIGHT_FRACTION: parseFloat(document.getElementById('input-greenlight-frac').value || '0.15'),
      THUMBNAIL_SURFACE: document.getElementById('input-thumb-surface').value,
      VIDEO_TITLE: document.getElementById('input-video-title').value.trim(),
      VIDEO_PREMISE: document.getElementById('input-video-premise').value.trim(),
      THUMBNAILS_DIR: document.getElementById('input-thumbnails-dir').value.trim(),
      COMPETITORS_DIR: document.getElementById('input-competitors-dir').value.trim(),
      INBOX_DIR: document.getElementById('input-inbox-dir').value.trim(),
      PAIRS_DIR: document.getElementById('input-pairs-dir').value.trim(),
      CONCEPTS_DIR: document.getElementById('input-concepts-dir').value.trim(),
      OUTCOME_CREATOR_ID: document.getElementById('input-outcome-creator').value.trim() || 'SELF_USER',
      OUTCOME_WINNER_FILE: document.getElementById('input-outcome-winner').value.trim(),
      OUTCOME_FLOP_FILE: document.getElementById('input-outcome-flop').value.trim(),
      OUTCOME_WINNER_VIEWS: parseInt(document.getElementById('input-outcome-win-views').value || '0', 10),
      OUTCOME_FLOP_VIEWS: parseInt(document.getElementById('input-outcome-flop-views').value || '0', 10),
      OUTCOME_NOTES: document.getElementById('input-outcome-notes').value.trim(),
    };
  }

  let pollTimer = null;
  let logCursor = 0;
  let shutdownTimer = null;
  let shutdownSecs = 15;

  function clearShutdownCountdown() {
    if (shutdownTimer) { clearInterval(shutdownTimer); shutdownTimer = null; }
    document.getElementById('shutdown-banner').hidden = true;
  }
  function startShutdownCountdown(reason) {
    clearShutdownCountdown();
    shutdownSecs = 15;
    const banner = document.getElementById('shutdown-banner');
    const txt = document.getElementById('shutdown-text');
    banner.hidden = false;
    txt.textContent = `${reason} Auto-disconnecting VM in ${shutdownSecs}s to save CU...`;
    shutdownTimer = setInterval(async () => {
      shutdownSecs -= 1;
      if (shutdownSecs <= 0) {
        clearShutdownCountdown();
        await callPy('neurolab.shutdown_now', []);
      } else {
        txt.textContent = `${reason} Auto-disconnecting VM in ${shutdownSecs}s to save CU...`;
      }
    }, 1000);
  }
  document.getElementById('btn-cancel-shutdown').addEventListener('click', () => {
    clearShutdownCountdown();
    toast('Auto-disconnect cancelled — runtime stays alive.');
  });
  document.getElementById('btn-shutdown-now').addEventListener('click', async () => {
    clearShutdownCountdown();
    const r = await callPy('neurolab.shutdown_now', []);
    if (r && r.ok) toast('Disconnecting Colab runtime...');
  });

  async function downloadOutput(pathStr) {
    const r = await callPy('neurolab.download_output', [pathStr]);
    if (!r || !r.ok) { if (r && r.error) toast(r.error); return; }
    const bin = atob(r.b64 || '');
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const blob = new Blob([bytes], { type: r.mime || 'application/octet-stream' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = r.name || 'report';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    toast(`Downloaded ${r.name}`);
  }

  async function pollLoop() {
    const st = await callPy('neurolab.poll_run', [logCursor]);
    if (!st || st.offline) return;
    const logEl = document.getElementById('run-log');
    if (Array.isArray(st.logs_delta) && st.logs_delta.length) {
      logEl.textContent += (logEl.textContent ? '\n' : '') + st.logs_delta.join('\n');
      logEl.scrollTop = logEl.scrollHeight;
    }
    if (typeof st.next_idx === 'number') logCursor = st.next_idx;

    if (st.done) {
      clearInterval(pollTimer); pollTimer = null;
      document.getElementById('btn-run').disabled = false;
      if (st.error) {
        document.getElementById('run-status-text').textContent = 'Run failed — ' + st.error;
        if (st.unassign_on_error) startShutdownCountdown('Error saved to Drive.');
      } else {
        document.getElementById('run-status-text').textContent = 'Completed — outputs saved to Google Drive';
        const outs = st.outputs || [];
        const row = document.getElementById('outputs-row');
        row.innerHTML = outs.map(o =>
          `<button type="button" class="btn btn-sm" data-dl="${esc(o.path)}">⬇ ${esc(o.name)} (${esc(o.size_mb)} MB)</button>`
        ).join('');
        row.querySelectorAll('[data-dl]').forEach(b =>
          b.addEventListener('click', e => downloadOutput(e.currentTarget.dataset.dl))
        );
        document.getElementById('outputs-card').hidden = (outs.length === 0);
        if (st.auto_unassign) startShutdownCountdown('All files verified on Drive.');
      }
    }
  }

  document.getElementById('btn-run').addEventListener('click', async () => {
    clearShutdownCountdown();
    const cfg = collectConfig();
    const runPanel = document.getElementById('run-panel');
    runPanel.hidden = false;
    document.getElementById('outputs-card').hidden = true;
    document.getElementById('run-log').textContent = '';
    document.getElementById('run-mode-pill').textContent = cfg.MODE;
    document.getElementById('run-status-text').textContent = 'Starting...';
    logCursor = 0;

    const r = await callPy('neurolab.start_run', [cfg]);
    if (!r || !r.ok) {
      document.getElementById('run-status-text').textContent = r && r.offline ? 'Preview mode (run inside Google Colab)' : (r && r.error ? r.error : 'Could not start.');
      return;
    }
    document.getElementById('btn-run').disabled = true;
    document.getElementById('run-status-text').textContent = 'Running...';
    pollTimer = setInterval(pollLoop, 1000);
  });
})();
</script>
</body>
</html>
"""


def build_colab_studio_html(initial_state: Dict[str, Any]) -> str:
    """Renders the calm monochrome-first M3X NeuroLab Studio Control Panel HTML."""
    return _STUDIO_TEMPLATE.replace("__STATE_JSON__", _safe_json_for_script(initial_state))


def launch_colab_studio(drive_root: str = "/content/drive/MyDrive/NeuroLab") -> None:
    """Mounts Drive (if needed), scans folders, registers Colab RPC callbacks, and renders Studio UI."""
    try:
        from google.colab import drive, output, runtime  # type: ignore[import-not-found]
        from IPython.display import HTML, JSON, display  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("launch_colab_studio() runs inside Google Colab.") from exc

    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive", force_remount=False)

    dirs = ensure_drive_layout(Path(drive_root))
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

    output.register_callback("neurolab.scan_folder", lambda folder, kind="images": JSON(scan_folder_state(folder, kind)))
    output.register_callback("neurolab.upload_file", lambda folder, name, b64: JSON(save_uploaded_file(folder, name, b64)))
    output.register_callback("neurolab.delete_file", lambda folder, name: JSON(delete_folder_file(folder, name)))
    output.register_callback("neurolab.create_starter_csv", lambda folder, name="ideas.csv": JSON(create_starter_concepts_csv(folder, name)))
    output.register_callback("neurolab.start_run", lambda cfg: JSON(start_background_run(dict(cfg))))
    output.register_callback("neurolab.poll_run", lambda since_idx=0: JSON(poll_background_run(since_idx)))
    output.register_callback("neurolab.download_output", lambda path_str: JSON(read_output_file_b64(path_str)))

    def _shutdown_now():
        try:
            drive.flush_and_unmount()
        except Exception:
            pass
        try:
            runtime.unassign()
        except Exception:
            pass
        return JSON({"ok": True})

    output.register_callback("neurolab.shutdown_now", _shutdown_now)

    initial_state = {
        "drive_ready": Path("/content/drive/MyDrive").exists(),
        "hardware": {"has_cuda": has_cuda, "gpu_name": gpu_name, "vram_gb": vram_gb},
        "dirs": {k: str(v) for k, v in dirs.items()},
        "surfaces": {k: v["label"] for k, v in THUMBNAIL_SURFACES_2026.items()},
        "scans": {
            "thumbnails": scan_folder_state(dirs["thumbnails"], "images"),
            "competitors": scan_folder_state(dirs["thumbnails_competitors"], "images"),
            "inbox": scan_folder_state(dirs["inbox"], "videos"),
            "concepts": scan_folder_state(dirs["concepts"], "csv"),
            "pairs": scan_folder_state(dirs["pairs"], "pairs"),
        },
    }
    display(HTML(build_colab_studio_html(initial_state)))
