"""100% Authentic M3X UI v1.0.0 NeuroLab Studio Control Panel for Google Colab Pro.

Built verbatim on https://m3x.umer.ai components (App Bar, Tabs with spring indicator,
Cards, Outlined Text Fields, Outlined Selects, Switches, Accordion, Trailing Side Sheet,
Theme Controller, Wavy Progress, Banner, Snackbar, and Design Tokens).

In Google Colab, `launch_colab_studio()` emits a pure HTML fragment (no <!DOCTYPE>/<html>/
<head>/<body>) with server-side pre-rendered values and an idempotent async M3X CDN loader
that calls `M3X.initTheme()` and `M3X.init()` once loaded.
"""

from __future__ import annotations

import base64
import csv
import html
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


# --- Server-Side M3X Component Markup Helpers (100% Verbatim M3X v1.0.0) ---

def _m3_text_field(
    input_id: str,
    label: str,
    value: str = "",
    input_type: str = "text",
    supporting: str = "",
    mono: bool = False,
    step: str = "",
    min_v: str = "",
    max_v: str = "",
) -> str:
    extra = ""
    if step:
        extra += f' step="{html.escape(step)}"'
    if min_v:
        extra += f' min="{html.escape(min_v)}"'
    if max_v:
        extra += f' max="{html.escape(max_v)}"'
    desc_attr = f' aria-describedby="{html.escape(input_id)}-support"' if supporting else ""
    cls_in = "m3-text-field__input nl-mono" if mono else "m3-text-field__input"
    sup_html = (
        f'<div class="m3-text-field__supporting">'
        f'<span id="{html.escape(input_id)}-support" class="m3-text-field__supporting-text">'
        f'{html.escape(supporting)}</span></div>'
        if supporting
        else ""
    )
    return (
        f'<div class="m3-text-field m3-text-field--outlined" data-m3-text-field>'
        f'<div class="m3-text-field__container">'
        f'<div class="m3-text-field__field">'
        f'<input class="{cls_in}" id="{html.escape(input_id)}" name="{html.escape(input_id)}" '
        f'type="{html.escape(input_type)}" value="{html.escape(str(value))}" placeholder=" "{desc_attr}{extra}>'
        f'<label class="m3-text-field__label" for="{html.escape(input_id)}">{html.escape(label)}</label>'
        f'</div></div>{sup_html}</div>'
    )


def _m3_select(
    select_id: str,
    hidden_input_id: str,
    label: str,
    options: Sequence[tuple[str, str]],
    selected_value: str,
) -> str:
    sel_lbl = options[0][1] if options else selected_value
    opts_html: List[str] = []
    for val, lbl in options:
        is_sel = val == selected_value
        if is_sel:
            sel_lbl = lbl
        opts_html.append(
            f'<li class="m3-select__option" role="option" data-value="{html.escape(val)}" '
            f'aria-selected="{"true" if is_sel else "false"}">'
            f'<span class="m3-select__option-text">{html.escape(lbl)}</span></li>'
        )
    return (
        f'<div class="m3-select m3-select--outlined" data-m3-select id="{html.escape(select_id)}">'
        f'<input type="hidden" id="{html.escape(hidden_input_id)}" name="{html.escape(hidden_input_id)}" value="{html.escape(selected_value)}">'
        f'<div class="m3-select__control">'
        f'<button class="m3-select__trigger" type="button" id="{html.escape(select_id)}-trig" '
        f'role="combobox" aria-haspopup="listbox" aria-expanded="false" '
        f'aria-controls="{html.escape(select_id)}-listbox" '
        f'aria-labelledby="{html.escape(select_id)}-lbl {html.escape(select_id)}-val">'
        f'<span class="m3-select__field">'
        f'<span id="{html.escape(select_id)}-val" class="m3-select__value">{html.escape(sel_lbl)}</span>'
        f'<span id="{html.escape(select_id)}-lbl" class="m3-select__label">{html.escape(label)}</span>'
        f'</span>'
        f'<span class="m3-select__arrow" aria-hidden="true">'
        f'<svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 10l5 5 5-5z"/></svg>'
        f'</span></button></div>'
        f'<ul id="{html.escape(select_id)}-listbox" class="m3-select__listbox" role="listbox" '
        f'aria-labelledby="{html.escape(select_id)}-lbl" hidden>{"".join(opts_html)}</ul></div>'
    )


def _m3_switch(input_id: str, label: str, checked: bool = True) -> str:
    chk_attr = ' checked aria-checked="true"' if checked else ' aria-checked="false"'
    return (
        f'<div class="m3-switch" data-m3-switch>'
        f'<span class="m3-switch__control">'
        f'<input class="m3-switch__input" type="checkbox" role="switch" id="{html.escape(input_id)}"{chk_attr}>'
        f'<span class="m3-switch__track" aria-hidden="true">'
        f'<span class="m3-switch__thumb-anchor"><span class="m3-switch__halo"></span>'
        f'<span class="m3-switch__thumb">'
        f'<svg class="m3-icon m3-switch__icon m3-switch__icon--on" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z"/></svg>'
        f'<svg class="m3-icon m3-switch__icon m3-switch__icon--off" viewBox="0 0 24 24" aria-hidden="true"><path d="M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/></svg>'
        f'</span></span></span></span>'
        f'<label class="m3-switch__label" for="{html.escape(input_id)}">{html.escape(label)}</label>'
        f'</div>'
    )


def _render_initial_image_tiles(scan: Optional[Dict[str, Any]]) -> str:
    items = list((scan or {}).get("items") or [])
    if not items:
        return ""
    tiles: List[str] = []
    for it in items:
        name = html.escape(str(it.get("name") or ""))
        asp = html.escape(str(it.get("aspect_label") or ""))
        dims = html.escape(str(it.get("dims") or ""))
        url = str(it.get("thumb_data_url") or "")
        img_html = (
            f'<img src="{html.escape(url)}" alt="{name}" class="nl-prev-img">'
            if url
            else '<span class="m3-body-small nl-muted">No preview</span>'
        )
        tiles.append(
            f'<article class="m3-card m3-card--outlined nl-prev-card">'
            f'<button type="button" class="m3-icon-button m3-icon-button--tonal nl-prev-del" '
            f'data-del="{name}" aria-label="Remove {name}">'
            f'<svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/></svg>'
            f'</button>'
            f'<div class="nl-prev-media">{img_html}</div>'
            f'<div class="nl-prev-body"><div class="m3-label-medium nl-ellipsis" title="{name}">{name}</div>'
            f'<div class="m3-body-small nl-muted nl-mono">{asp} · {dims}</div></div></article>'
        )
    return "".join(tiles)


def _render_initial_inbox_rows(scan: Optional[Dict[str, Any]]) -> str:
    items = list((scan or {}).get("items") or [])
    if not items:
        return '<div class="m3-list__item"><div class="m3-list__content"><span class="m3-list__supporting-text">No videos found in this folder yet.</span></div></div>'
    rows = []
    for it in items:
        nm = html.escape(str(it.get("name") or ""))
        sz = html.escape(str(it.get("size_mb") or 0))
        rows.append(
            f'<div class="m3-list__item"><div class="m3-list__content">'
            f'<span class="m3-list__headline nl-mono">{nm}</span>'
            f'<span class="m3-list__supporting-text">{sz} MB</span></div></div>'
        )
    return "".join(rows)


def _format_initial_concepts_status(scan: Optional[Dict[str, Any]], target_csv: str = "ideas.csv") -> str:
    items = list((scan or {}).get("items") or [])
    for x in items:
        if str(x.get("name")) == target_csv:
            return f"Found {x['name']} ({x.get('row_count', 0)} ideas, {x.get('size_kb', 0)} KB)"
    if items:
        names = ", ".join(str(x.get("name")) for x in items)
        return f"{len(items)} CSV file(s) found ({names})"
    return "No ideas.csv found yet."


def _format_initial_pairs_summary(scan: Optional[Dict[str, Any]]) -> str:
    pc = int((scan or {}).get("pair_count") or (scan or {}).get("count") or 0)
    cc = int((scan or {}).get("creator_count") or 0)
    if pc > 0:
        return f"Detected {pc} matched pair(s) across {cc} creator(s)."
    return "No matched pairs found yet — add 4+ outlier/flop pairs."


_STUDIO_CSS = """
/* Layout-only spacing layered over M3X UI (@layer m3.tokens, m3.base, m3.components, m3.utilities) */
#neurolab-studio-root {
  background: var(--md-sys-color-surface);
  color: var(--md-sys-color-on-surface);
  font-family: var(--md-ref-typeface-plain, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif);
  min-block-size: 580px;
  padding: var(--md-sys-spacing-3) var(--md-sys-spacing-4) var(--md-sys-spacing-6);
  border-radius: var(--md-sys-shape-corner-large);
  border: 1px solid var(--md-sys-color-outline-variant);
  position: relative;
}
#neurolab-studio-root * { box-sizing: border-box; }
.nl-shell { max-inline-size: 1060px; margin-inline: auto; display: grid; gap: var(--md-sys-spacing-3); }
.nl-mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-variant-numeric: tabular-nums; }
.nl-muted { color: var(--md-sys-color-on-surface-variant); }
.nl-ellipsis { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.nl-appbar-wrap { border-radius: var(--md-sys-shape-corner-large); overflow: hidden; border: 1px solid var(--md-sys-color-outline-variant); }
.nl-status-chips { display: flex; flex-wrap: wrap; align-items: center; gap: var(--md-sys-spacing-2); }
.nl-card-pad { padding: var(--md-sys-spacing-4); display: grid; gap: var(--md-sys-spacing-4); }
.nl-row-path { display: grid; grid-template-columns: 1fr auto auto; gap: var(--md-sys-spacing-2); align-items: center; }
.nl-grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--md-sys-spacing-3); align-items: start; }
.nl-grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--md-sys-spacing-3); align-items: start; }
.nl-dropzone {
  padding: var(--md-sys-spacing-5) var(--md-sys-spacing-4);
  text-align: center; cursor: pointer; border-style: dashed;
  border-color: var(--md-sys-color-outline);
  background: var(--md-sys-color-surface-container-low);
  display: grid; justify-items: center; gap: var(--md-sys-spacing-1);
}
.nl-dropzone.is-drag-over {
  border-color: var(--md-sys-color-primary);
  background: var(--md-sys-color-primary-container);
  color: var(--md-sys-color-on-primary-container);
}
.nl-prev-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(144px, 1fr)); gap: var(--md-sys-spacing-2); }
.nl-prev-card { position: relative; overflow: hidden; padding: var(--md-sys-spacing-1); background: var(--md-sys-color-surface-container-low); }
.nl-prev-media {
  block-size: 80px; display: flex; align-items: center; justify-content: center;
  background: var(--md-sys-color-surface-container-highest);
  border-radius: var(--md-sys-shape-corner-small); overflow: hidden;
}
.nl-prev-img { max-inline-size: 100%; max-block-size: 100%; object-fit: contain; display: block; }
.nl-prev-body { padding: var(--md-sys-spacing-1) var(--md-sys-spacing-1) 0; }
.nl-prev-del { position: absolute; inset-block-start: 6px; inset-inline-end: 6px; inline-size: 28px; block-size: 28px; z-index: 2; }
.nl-action-bar {
  display: grid; grid-template-columns: 1fr auto auto; gap: var(--md-sys-spacing-3); align-items: center;
  padding: var(--md-sys-spacing-3) var(--md-sys-spacing-4);
}
.nl-switches { display: grid; gap: var(--md-sys-spacing-3); }
.nl-log-pre {
  margin: 0; padding: var(--md-sys-spacing-3);
  background: var(--md-sys-color-surface-container-lowest);
  color: var(--md-sys-color-on-surface);
  border: 1px solid var(--md-sys-color-outline-variant);
  border-radius: var(--md-sys-shape-corner-medium);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 11.5px; line-height: 1.5; max-block-size: 240px;
  overflow-y: auto; white-space: pre-wrap; word-break: break-word;
}
.nl-out-row { display: flex; flex-wrap: wrap; gap: var(--md-sys-spacing-2); }
.nl-inline-toast {
  position: fixed; inset-block-end: 16px; inset-inline-end: 16px; z-index: 1200;
  padding: var(--md-sys-spacing-2) var(--md-sys-spacing-4);
  background: var(--md-sys-color-inverse-surface);
  color: var(--md-sys-color-inverse-on-surface);
  border-radius: var(--md-sys-shape-corner-small); display: none;
}
@media (max-width: 760px) {
  .nl-grid-2, .nl-grid-3, .nl-row-path, .nl-action-bar { grid-template-columns: 1fr; }
}
"""

_STUDIO_JS_TEMPLATE = r"""
(() => {
  'use strict';
  const STATE = __STATE_JSON__;
  const ROOT_EL = document.getElementById('neurolab-studio-root');
  const SHEET_EL = document.getElementById('settings-sheet');
  const IN_COLAB = Boolean(window.google && window.google.colab && window.google.colab.kernel);

  // Dynamically ensure M3X CSS & JS load cleanly inside Google Colab output iframes
  function ensureM3XAssets() {
    const cssUrl = 'https://m3x.umer.ai/cdn/v1/m3x.min.css';
    const jsUrl = 'https://m3x.umer.ai/cdn/v1/m3x.min.js';
    if (!document.querySelector('link[href="' + cssUrl + '"]')) {
      const link = document.createElement('link');
      link.rel = 'stylesheet';
      link.href = cssUrl;
      document.head.appendChild(link);
    }
    const bootM3X = () => {
      if (!window.M3X) return;
      try {
        const htmlEl = document.documentElement;
        if (!htmlEl.getAttribute('data-m3-theme')) htmlEl.setAttribute('data-m3-theme', 'dark');
        if (!htmlEl.getAttribute('data-m3-scheme')) htmlEl.setAttribute('data-m3-scheme', 'baseline');
        if (!htmlEl.getAttribute('data-m3-motion')) htmlEl.setAttribute('data-m3-motion', 'expressive');
        window.M3X.initTheme({ target: htmlEl });
        window.M3X.init(ROOT_EL);
        window.M3X.init(SHEET_EL);
      } catch (_e) {}
    };
    if (window.M3X) {
      bootM3X();
    } else {
      let existing = document.querySelector('script[src="' + jsUrl + '"]');
      if (existing) {
        existing.addEventListener('load', bootM3X, { once: true });
      } else {
        const s = document.createElement('script');
        s.src = jsUrl;
        s.async = true;
        s.addEventListener('load', bootM3X, { once: true });
        document.head.appendChild(s);
      }
    }
  }
  ensureM3XAssets();

  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }
  function notify(msg) {
    const text = String(msg || '');
    if (window.M3X && typeof window.M3X.toast === 'function') {
      try { window.M3X.toast({ message: text }); return; } catch (_e) {}
    }
    const el = document.getElementById('studio-toast');
    el.textContent = text;
    el.style.display = 'block';
    clearTimeout(notify._t);
    notify._t = setTimeout(() => { el.style.display = 'none'; }, 3200);
  }

  async function callPy(fnName, args) {
    if (!IN_COLAB) {
      notify('Preview mode — open inside Google Colab to run live Drive actions.');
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

  // Sync Inbox <-> Outcome Inbox text fields
  const inboxInp = document.getElementById('input-inbox-dir');
  const outcomeInboxInp = document.getElementById('input-outcome-inbox-dir');
  inboxInp.addEventListener('input', e => { outcomeInboxInp.value = e.target.value; });
  outcomeInboxInp.addEventListener('input', e => { inboxInp.value = e.target.value; });

  // Tabs & primary Run button label
  const RUN_LABELS = {
    THUMBNAIL_AB_DUEL: 'Run Covers & Thumbnails',
    PRE_SHOOT_CONCEPT_KILLER: 'Run Concept Killer',
    ANALYZE_INBOX_AB_DUEL: 'Run Video A/B Duel',
    CALIBRATE_NICHE_PAIRS: 'Run Niche Calibration',
    LOG_REAL_OUTCOME: 'Log Outcome & Refit',
  };
  let activeMode = 'THUMBNAIL_AB_DUEL';

  function syncActiveTabState(tabKey) {
    document.querySelectorAll('#studio-tabs [data-tab]').forEach(btn => {
      const on = btn.dataset.tab === tabKey;
      btn.classList.toggle('is-active', on);
      btn.setAttribute('aria-selected', on ? 'true' : 'false');
      btn.tabIndex = on ? 0 : -1;
      if (on) activeMode = btn.dataset.mode || activeMode;
    });
    ['thumbnails', 'concepts', 'inbox', 'pairs', 'outcome'].forEach(k => {
      const p = document.getElementById('panel-' + k);
      if (p) p.hidden = (k !== tabKey);
    });
    const runLbl = document.querySelector('#btn-run .m3-button__label');
    if (runLbl) runLbl.textContent = RUN_LABELS[activeMode] || 'Run';
  }
  const tabHost = document.getElementById('studio-tabs');
  tabHost.addEventListener('m3:tabs-change', e => {
    const k = e.detail && e.detail.tab && e.detail.tab.dataset ? e.detail.tab.dataset.tab : null;
    if (k) syncActiveTabState(k);
  });
  tabHost.querySelectorAll('[data-tab]').forEach(btn =>
    btn.addEventListener('click', e => syncActiveTabState(e.currentTarget.dataset.tab))
  );

  // M3X Select change handler for conditional custom API fields
  const llmSelEl = document.getElementById('select-llm-backend');
  function updateCustomApiVis(val) {
    document.getElementById('custom-api-fields').hidden = (val !== 'OPENAI_COMPAT_API');
  }
  llmSelEl.addEventListener('m3:change', e => {
    const val = (e.detail && e.detail.value) || document.getElementById('input-llm-backend').value;
    updateCustomApiVis(val);
  });

  // Fallback Sheet open/close if CDN script is slow/offline
  document.getElementById('btn-toggle-settings').addEventListener('click', () => {
    if (window.M3X && typeof window.M3X.openSheet === 'function') return;
    SHEET_EL.hidden = false;
    SHEET_EL.classList.add('m3-sheet--open');
  });
  SHEET_EL.querySelectorAll('[data-m3-sheet-close]').forEach(btn =>
    btn.addEventListener('click', () => {
      if (window.M3X && typeof window.M3X.closeSheet === 'function') return;
      SHEET_EL.classList.remove('m3-sheet--open');
      SHEET_EL.hidden = true;
    })
  );

  // Dynamic renderers for folder scans
  function bindDeleteButtons(gridEl, folderInputId, onAfterDelete) {
    gridEl.querySelectorAll('[data-del]').forEach(btn => btn.addEventListener('click', async e => {
      const name = e.currentTarget.dataset.del;
      const folder = document.getElementById(folderInputId).value.trim();
      const resp = await callPy('neurolab.delete_file', [folder, name]);
      if (resp && resp.ok) {
        notify('Removed ' + name);
        onAfterDelete();
      } else if (resp && resp.error) {
        notify(resp.error);
      }
    }));
  }

  function renderImageGrid(gridId, countId, scan, folderInputId, onAfterDelete) {
    const items = (scan && scan.items) || [];
    const cnt = scan && typeof scan.count === 'number' ? scan.count : items.length;
    document.getElementById(countId).textContent = cnt + ' ' + (countId === 'comp-count-pill' ? 'rivals' : 'images');
    const grid = document.getElementById(gridId);
    grid.innerHTML = items.map(it =>
      '<article class="m3-card m3-card--outlined nl-prev-card">' +
      '<button type="button" class="m3-icon-button m3-icon-button--tonal nl-prev-del" data-del="' + esc(it.name) + '" aria-label="Remove ' + esc(it.name) + '">' +
      '<svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/></svg>' +
      '</button>' +
      '<div class="nl-prev-media">' + (it.thumb_data_url ? '<img src="' + esc(it.thumb_data_url) + '" alt="' + esc(it.name) + '" class="nl-prev-img">' : '<span class="m3-body-small nl-muted">No preview</span>') + '</div>' +
      '<div class="nl-prev-body"><div class="m3-label-medium nl-ellipsis" title="' + esc(it.name) + '">' + esc(it.name) + '</div>' +
      '<div class="m3-body-small nl-muted nl-mono">' + esc(it.aspect_label || '') + ' · ' + esc(it.dims || '') + '</div></div></article>'
    ).join('');
    bindDeleteButtons(grid, folderInputId, onAfterDelete);
    if (window.M3X) { try { window.M3X.init(grid); } catch (_e) {} }
  }

  function renderInboxList(scan) {
    const items = (scan && scan.items) || [];
    document.getElementById('inbox-count-pill').textContent = (scan ? scan.count || 0 : 0) + ' videos';
    const box = document.getElementById('inbox-file-list');
    box.innerHTML = items.length
      ? items.map(it => '<div class="m3-list__item"><div class="m3-list__content"><span class="m3-list__headline nl-mono">' + esc(it.name) + '</span><span class="m3-list__supporting-text">' + esc(it.size_mb) + ' MB</span></div></div>').join('')
      : '<div class="m3-list__item"><div class="m3-list__content"><span class="m3-list__supporting-text">No videos found in this folder yet.</span></div></div>';
  }

  function renderConceptsStatus(scan) {
    const items = (scan && scan.items) || [];
    const target = document.getElementById('input-concepts-csv').value.trim();
    const hit = items.find(x => x.name === target);
    document.getElementById('concepts-status').textContent = hit
      ? 'Found ' + hit.name + ' (' + hit.row_count + ' ideas, ' + hit.size_kb + ' KB)'
      : (items.length ? items.length + ' CSV file(s) found (' + items.map(x => x.name).join(', ') + ')' : 'No ideas.csv found yet.');
  }

  function renderPairsStatus(scan) {
    const pc = scan ? (scan.pair_count || scan.count || 0) : 0;
    const cc = scan ? (scan.creator_count || 0) : 0;
    document.getElementById('pairs-count-pill').textContent = pc + ' pairs';
    document.getElementById('pairs-summary').textContent = pc > 0
      ? 'Detected ' + pc + ' matched pair(s) across ' + cc + ' creator(s).'
      : 'No matched pairs found yet — add 4+ outlier/flop pairs.';
  }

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

  // Bind delete buttons on Python pre-rendered tiles immediately
  bindDeleteButtons(document.getElementById('thumb-preview-grid'), 'input-thumbnails-dir', scanThumbs);
  bindDeleteButtons(document.getElementById('comp-preview-grid'), 'input-competitors-dir', scanComps);

  document.getElementById('btn-scan-thumbs').addEventListener('click', scanThumbs);
  document.getElementById('btn-scan-comps').addEventListener('click', scanComps);
  document.getElementById('btn-scan-inbox').addEventListener('click', scanInbox);
  document.getElementById('btn-scan-concepts').addEventListener('click', scanConcepts);
  document.getElementById('btn-scan-pairs').addEventListener('click', scanPairs);

  // Drag & Drop Uploads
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
      if (st) st.textContent = 'Uploading ' + (i + 1) + '/' + files.length + ': ' + f.name + '...';
      const b64 = await readFileAsBase64(f);
      const resp = await callPy('neurolab.upload_file', [folder, f.name, b64]);
      if (resp && resp.ok) okCount++;
      else if (resp && resp.offline) { if (st) st.textContent = 'Preview mode (upload works live in Colab).'; return; }
      else if (resp && resp.error) notify(f.name + ': ' + resp.error);
    }
    if (st) st.textContent = okCount ? 'Uploaded ' + okCount + '/' + files.length + ' file(s) to ' + folder + '.' : '';
    if (okCount) afterFn();
  }
  function bindDropzone(dzId, inputId, folderInputId, statusId, afterFn) {
    const dz = document.getElementById(dzId);
    const inp = document.getElementById(inputId);
    dz.addEventListener('click', () => inp.click());
    dz.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); inp.click(); } });
    dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('is-drag-over'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('is-drag-over'));
    dz.addEventListener('drop', e => {
      e.preventDefault(); dz.classList.remove('is-drag-over');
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
    if (r && r.ok) { notify('Created ' + r.name); scanConcepts(); }
    else if (r && r.error) notify(r.error);
  });

  // Config Collector & Non-Blocking Background Runner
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
    txt.textContent = reason + ' Auto-disconnecting VM in ' + shutdownSecs + 's to save CU...';
    shutdownTimer = setInterval(async () => {
      shutdownSecs -= 1;
      if (shutdownSecs <= 0) {
        clearShutdownCountdown();
        await callPy('neurolab.shutdown_now', []);
      } else {
        txt.textContent = reason + ' Auto-disconnecting VM in ' + shutdownSecs + 's to save CU...';
      }
    }, 1000);
  }
  document.getElementById('btn-cancel-shutdown').addEventListener('click', () => {
    clearShutdownCountdown();
    notify('Auto-disconnect cancelled — runtime stays alive.');
  });
  document.getElementById('btn-shutdown-now').addEventListener('click', async () => {
    clearShutdownCountdown();
    const r = await callPy('neurolab.shutdown_now', []);
    if (r && r.ok) notify('Disconnecting Colab runtime...');
  });

  async function downloadOutput(pathStr) {
    const r = await callPy('neurolab.download_output', [pathStr]);
    if (!r || !r.ok) { if (r && r.error) notify(r.error); return; }
    const bin = atob(r.b64 || '');
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const blob = new Blob([bytes], { type: r.mime || 'application/octet-stream' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = r.name || 'report';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    notify('Downloaded ' + r.name);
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
      document.getElementById('run-progress').hidden = true;
      document.getElementById('btn-run').disabled = false;
      if (st.error) {
        document.getElementById('run-status-text').textContent = 'Run failed — ' + st.error;
        if (st.unassign_on_error) startShutdownCountdown('Error saved to Drive.');
      } else {
        document.getElementById('run-status-text').textContent = 'Completed — outputs verified on Google Drive';
        const outs = st.outputs || [];
        const row = document.getElementById('outputs-row');
        row.innerHTML = outs.map(o =>
          '<button type="button" class="m3-button m3-button--tonal m3-button--sm" data-dl="' + esc(o.path) + '" data-m3-ripple>' +
          '<span class="m3-button__label">Download ' + esc(o.name) + ' (' + esc(o.size_mb) + ' MB)</span></button>'
        ).join('');
        row.querySelectorAll('[data-dl]').forEach(b =>
          b.addEventListener('click', e => downloadOutput(e.currentTarget.dataset.dl))
        );
        document.getElementById('outputs-card').hidden = (outs.length === 0);
        if (window.M3X) { try { window.M3X.init(row); } catch (_e) {} }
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
    document.getElementById('run-progress').hidden = false;
    document.getElementById('run-status-text').textContent = 'Running...';
    pollTimer = setInterval(pollLoop, 1000);
  });

  // Expose STATE safely for inspection if needed
  ROOT_EL.dataset.hardwareReady = String(Boolean((STATE.hardware || {}).has_cuda));
})();
"""


def build_colab_studio_fragment(initial_state: Dict[str, Any]) -> str:
    """Renders a pure M3X UI v1.0.0 HTML fragment (no DOCTYPE/html/head/body) for Google Colab."""
    dirs = dict(initial_state.get("dirs") or {})
    hw = dict(initial_state.get("hardware") or {})
    scans = dict(initial_state.get("scans") or {})
    surfaces_map = dict(initial_state.get("surfaces") or {k: v["label"] for k, v in THUMBNAIL_SURFACES_2026.items()})
    drive_ready = bool(initial_state.get("drive_ready"))

    hw_label = f"{hw.get('gpu_name', 'GPU')} · {hw.get('vram_gb', 0)} GB" if hw.get("has_cuda") else "CPU runtime"
    drive_label = "Drive mounted" if drive_ready else "Local preview"
    gpu_hint = (
        f"GPU ready ({hw_label}) — drop 1–3 .mp4/.mov files into inbox above."
        if hw.get("has_cuda")
        else "Video mode uses L4 or T4 GPU (drop 1–3 .mp4/.mov files into inbox above)."
    )

    drive_root_val = str(dirs.get("root") or "/content/drive/MyDrive/NeuroLab")
    thumbs_val = str(dirs.get("thumbnails") or "/content/drive/MyDrive/NeuroLab/thumbnails")
    comps_val = str(dirs.get("thumbnails_competitors") or "/content/drive/MyDrive/NeuroLab/thumbnails/competitors")
    concepts_val = str(dirs.get("concepts") or "/content/drive/MyDrive/NeuroLab/concepts")
    inbox_val = str(dirs.get("inbox") or "/content/drive/MyDrive/NeuroLab/inbox")
    pairs_val = str(dirs.get("pairs") or "/content/drive/MyDrive/NeuroLab/pairs")

    thumb_scan = scans.get("thumbnails") or {}
    comp_scan = scans.get("competitors") or {}
    inbox_scan = scans.get("inbox") or {}
    concepts_scan = scans.get("concepts") or {}
    pairs_scan = scans.get("pairs") or {}

    thumb_count_txt = f"{int(thumb_scan.get('count') or len(thumb_scan.get('items') or []))} images"
    comp_count_txt = f"{int(comp_scan.get('count') or len(comp_scan.get('items') or []))} rivals"
    inbox_count_txt = f"{int(inbox_scan.get('count') or len(inbox_scan.get('items') or []))} videos"
    pairs_count_txt = f"{int(pairs_scan.get('pair_count') or pairs_scan.get('count') or 0)} pairs"

    surface_opts = [(k, str(lbl)) for k, lbl in surfaces_map.items()]
    platform_opts = [
        ("UNIVERSAL", "UNIVERSAL (TT + IG + YT)"),
        ("TIKTOK", "TIKTOK"),
        ("IG_REELS", "IG_REELS"),
        ("YT_SHORTS", "YT_SHORTS"),
    ]
    backend_opts = [
        ("DEEPSEEK_OFFICIAL_API", "DEEPSEEK_OFFICIAL_API"),
        ("LOCAL_QWEN3_COLAB", "LOCAL_QWEN3_COLAB"),
        ("OPENAI_COMPAT_API", "OPENAI_COMPAT_API"),
    ]
    ds_opts = [
        ("deepseek-flash", "deepseek-flash (Vision + Fast)"),
        ("deepseek-v4-pro", "deepseek-v4-pro"),
    ]

    js_block = _STUDIO_JS_TEMPLATE.replace("__STATE_JSON__", _safe_json_for_script(initial_state))

    return f"""<style>{_STUDIO_CSS}</style>
<div id="neurolab-studio-root" data-m3-theme="dark" data-m3-scheme="baseline" data-m3-motion="expressive">
  <div class="nl-shell">
    <div class="nl-appbar-wrap">
      <header class="m3-app-bar">
        <div class="m3-app-bar__row">
          <div style="display:flex;align-items:center;gap:var(--md-sys-spacing-3);flex-wrap:wrap;">
            <h1 class="m3-app-bar__title m3-title-large">NeuroLab Studio</h1>
            <div class="nl-status-chips">
              <span class="m3-badge m3-badge--large m3-badge--secondary nl-mono" id="hw-pill">{html.escape(hw_label)}</span>
              <span class="m3-badge m3-badge--large {'m3-badge--primary' if drive_ready else 'm3-badge--tonal'}" id="drive-pill">{html.escape(drive_label)}</span>
            </div>
          </div>
          <div class="m3-app-bar__trailing">
            <button type="button" class="m3-button m3-button--tonal m3-button--sm" id="btn-toggle-settings" data-m3-sheet-open="#settings-sheet" data-m3-ripple>
              <span class="m3-button__label">Settings &amp; Theme</span>
            </button>
          </div>
        </div>
      </header>
    </div>

    <div class="m3-tabs m3-tabs--scrollable" id="studio-tabs">
      <div class="m3-tabs__tablist" role="tablist" aria-label="NeuroLab workflow modes">
        <button type="button" id="tab-thumbnails" class="m3-tabs__tab m3-state-layer is-active" role="tab" aria-selected="true" aria-controls="panel-thumbnails" data-mode="THUMBNAIL_AB_DUEL" data-tab="thumbnails" tabindex="0">
          <span class="m3-tabs__content">
            <svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M21 19V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2zM8.5 13.5l2.5 3.01L14.5 12l4.5 6H5l3.5-4.5z"/></svg>
            <span>Covers &amp; Thumbnails</span>
          </span>
        </button>
        <button type="button" id="tab-concepts" class="m3-tabs__tab m3-state-layer" role="tab" aria-selected="false" aria-controls="panel-concepts" data-mode="PRE_SHOOT_CONCEPT_KILLER" data-tab="concepts" tabindex="-1">
          <span class="m3-tabs__content">
            <svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 21c0 .55.45 1 1 1h4c.55 0 1-.45 1-1v-1H9v1zm3-19C8.14 2 5 5.14 5 9c0 2.38 1.19 4.47 3 5.74V17c0 .55.45 1 1 1h6c.55 0 1-.45 1-1v-2.26c1.81-1.27 3-3.36 3-5.74 0-3.86-3.14-7-7-7z"/></svg>
            <span>Pre-Shoot Concepts</span>
          </span>
        </button>
        <button type="button" id="tab-inbox" class="m3-tabs__tab m3-state-layer" role="tab" aria-selected="false" aria-controls="panel-inbox" data-mode="ANALYZE_INBOX_AB_DUEL" data-tab="inbox" tabindex="-1">
          <span class="m3-tabs__content">
            <svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M17 10.5V7a1 1 0 0 0-1-1H4a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-3.5l4 4v-11l-4 4z"/></svg>
            <span>Video A/B Duel</span>
          </span>
        </button>
        <button type="button" id="tab-pairs" class="m3-tabs__tab m3-state-layer" role="tab" aria-selected="false" aria-controls="panel-pairs" data-mode="CALIBRATE_NICHE_PAIRS" data-tab="pairs" tabindex="-1">
          <span class="m3-tabs__content">
            <svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M16 6l2.29 2.29-4.88 4.88-4-4L2 16.59 3.41 18l6-6 4 4 6.3-6.29L22 12V6z"/></svg>
            <span>Calibrate Niche</span>
          </span>
        </button>
        <button type="button" id="tab-outcome" class="m3-tabs__tab m3-state-layer" role="tab" aria-selected="false" aria-controls="panel-outcome" data-mode="LOG_REAL_OUTCOME" data-tab="outcome" tabindex="-1">
          <span class="m3-tabs__content">
            <svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M19 3H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2zm-9 14l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z"/></svg>
            <span>Log Real Outcome</span>
          </span>
        </button>
        <span class="m3-tabs__indicator" aria-hidden="true"></span>
      </div>

      <div class="m3-tabs__panels">
        <!-- MODE 5: COVERS & THUMBNAILS -->
        <section id="panel-thumbnails" class="m3-tabs__panel" role="tabpanel" aria-labelledby="tab-thumbnails">
          <article class="m3-card m3-card--elevated">
            <div class="m3-card__body nl-card-pad">
              <div class="nl-row-path">
                {_m3_text_field("input-thumbnails-dir", "Thumbnails Folder (Drive or custom path)", thumbs_val, mono=True)}
                <button type="button" class="m3-button m3-button--outlined m3-button--md" id="btn-scan-thumbs" data-m3-ripple><span class="m3-button__label">Scan</span></button>
                <span class="m3-badge m3-badge--large m3-badge--tonal nl-mono" id="thumb-count-pill">{html.escape(thumb_count_txt)}</span>
              </div>

              <div class="m3-card m3-card--outlined m3-state-layer nl-dropzone" id="thumb-dropzone" role="button" tabindex="0" aria-label="Drop or click to upload cover images">
                <svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M19.35 10.04A7.49 7.49 0 0 0 12 4C9.11 4 6.6 5.64 5.35 8.04A5.994 5.994 0 0 0 0 14c0 3.31 2.69 6 6 6h13c2.76 0 5-2.24 5-5 0-2.64-2.05-4.78-4.65-4.96zM14 13v4h-4v-4H7l5-5 5 5h-3z"/></svg>
                <span class="m3-title-small">Drop thumbnail or cover images here, or click to browse</span>
                <span class="m3-body-small nl-muted">PNG, JPG, WebP · any aspect ratio (16:9, 9:16, 4:5, 1.91:1, 1:1, 2:3) · saved directly to folder above</span>
                <input type="file" id="thumb-file-input" multiple accept="image/*" hidden>
              </div>
              <p class="m3-body-small nl-muted" id="thumb-upload-status" style="margin:0;"></p>
              <div class="nl-prev-grid" id="thumb-preview-grid">{_render_initial_image_tiles(thumb_scan)}</div>

              <div class="nl-grid-2">
                {_m3_select("select-thumb-surface", "input-thumb-surface", "Target Surface / Aspect", surface_opts, "AUTO_UNIVERSAL")}
                {_m3_text_field("input-video-title", "Headline / Title (optional)", "", supporting="Checks curiosity gap & title redundancy")}
              </div>
              {_m3_text_field("input-video-premise", "Content Premise (optional)", "", supporting="1 short line describing what the video or article delivers")}

              <hr class="m3-divider">
              <div class="m3-accordion" data-m3-accordion>
                <details class="m3-accordion__item" id="competitors-details">
                  <summary class="m3-accordion__trigger m3-state-layer">
                    <span class="m3-accordion__trigger-text">
                      <span class="m3-accordion__title">Compare against rival covers (optional)</span>
                      <span class="m3-accordion__subtitle">Drop 3–8 niche competitors to measure 3×2 Feed Pop-Out</span>
                    </span>
                    <svg class="m3-icon m3-accordion__chevron" viewBox="0 0 24 24" aria-hidden="true"><path d="M16.59 8.59L12 13.17 7.41 8.59 6 10l6 6 6-6z"/></svg>
                  </summary>
                  <div class="m3-accordion__content nl-card-pad" style="padding-inline:0;">
                    <div class="nl-row-path">
                      {_m3_text_field("input-competitors-dir", "Competitors Folder", comps_val, mono=True)}
                      <button type="button" class="m3-button m3-button--outlined m3-button--sm" id="btn-scan-comps" data-m3-ripple><span class="m3-button__label">Scan</span></button>
                      <span class="m3-badge m3-badge--large m3-badge--tonal nl-mono" id="comp-count-pill">{html.escape(comp_count_txt)}</span>
                    </div>
                    <div class="m3-card m3-card--outlined m3-state-layer nl-dropzone" id="comp-dropzone" role="button" tabindex="0">
                      <span class="m3-title-small">Drop 3–8 rival covers here, or click to browse</span>
                      <input type="file" id="comp-file-input" multiple accept="image/*" hidden>
                    </div>
                    <div class="nl-prev-grid" id="comp-preview-grid">{_render_initial_image_tiles(comp_scan)}</div>
                  </div>
                </details>
              </div>
            </div>
          </article>
        </section>

        <!-- MODE 1: PRE-SHOOT CONCEPTS -->
        <section id="panel-concepts" class="m3-tabs__panel" role="tabpanel" aria-labelledby="tab-concepts" hidden>
          <article class="m3-card m3-card--elevated">
            <div class="m3-card__body nl-card-pad">
              <div class="nl-grid-2">
                {_m3_text_field("input-concepts-dir", "Concepts Folder", concepts_val, mono=True)}
                <div style="display:grid;grid-template-columns:1fr auto;gap:var(--md-sys-spacing-2);align-items:center;">
                  {_m3_text_field("input-concepts-csv", "CSV Filename", "ideas.csv", mono=True)}
                  <button type="button" class="m3-button m3-button--outlined m3-button--md" id="btn-scan-concepts" data-m3-ripple><span class="m3-button__label">Scan</span></button>
                </div>
              </div>
              <div class="m3-card m3-card--outlined m3-state-layer nl-dropzone" id="csv-dropzone" role="button" tabindex="0">
                <svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M14 2H6c-1.1 0-1.99.9-1.99 2L4 20c0 1.1.89 2 1.99 2H18c1.1 0 2-.9 2-2V8l-6-6zm2 16H8v-2h8v2zm0-4H8v-2h8v2zm-3-5V3.5L18.5 9H13z"/></svg>
                <span class="m3-title-small">Drop ideas.csv here, or click to browse</span>
                <span class="m3-body-small nl-muted">Required columns: idea_id, hook_line, premise, payoff</span>
                <input type="file" id="csv-file-input" accept=".csv,text/csv" hidden>
              </div>
              <div style="display:flex;align-items:center;justify-content:space-between;gap:var(--md-sys-spacing-3);flex-wrap:wrap;">
                <button type="button" class="m3-button m3-button--tonal m3-button--sm" id="btn-create-csv" data-m3-ripple><span class="m3-button__label">Create Starter ideas.csv</span></button>
                <span class="m3-body-small nl-muted" id="concepts-status">{html.escape(_format_initial_concepts_status(concepts_scan))}</span>
              </div>
              <div style="max-inline-size:260px;">
                {_m3_text_field("input-greenlight-frac", "Greenlight Top Fraction", "0.15", input_type="number", step="0.05", min_v="0.05", max_v="0.50", mono=True)}
              </div>
            </div>
          </article>
        </section>

        <!-- MODE 2: VIDEO A/B DUEL -->
        <section id="panel-inbox" class="m3-tabs__panel" role="tabpanel" aria-labelledby="tab-inbox" hidden>
          <article class="m3-card m3-card--elevated">
            <div class="m3-card__body nl-card-pad">
              <div class="nl-row-path">
                {_m3_text_field("input-inbox-dir", "Video Inbox Folder", inbox_val, mono=True)}
                <button type="button" class="m3-button m3-button--outlined m3-button--md" id="btn-scan-inbox" data-m3-ripple><span class="m3-button__label">Scan</span></button>
                <span class="m3-badge m3-badge--large m3-badge--tonal nl-mono" id="inbox-count-pill">{html.escape(inbox_count_txt)}</span>
              </div>
              <div class="m3-list" id="inbox-file-list" role="list">{_render_initial_inbox_rows(inbox_scan)}</div>
              <div class="nl-grid-2">
                {_m3_select("select-target-platform", "input-target-platform", "Target Vertical Platform", platform_opts, "UNIVERSAL")}
                <p class="m3-body-small nl-muted" id="gpu-hint" style="align-self:center;margin:0;">{html.escape(gpu_hint)}</p>
              </div>
            </div>
          </article>
        </section>

        <!-- MODE 3: CALIBRATE NICHE -->
        <section id="panel-pairs" class="m3-tabs__panel" role="tabpanel" aria-labelledby="tab-pairs" hidden>
          <article class="m3-card m3-card--elevated">
            <div class="m3-card__body nl-card-pad">
              <div class="nl-row-path">
                {_m3_text_field("input-pairs-dir", "Matched Pairs Folder", pairs_val, mono=True)}
                <button type="button" class="m3-button m3-button--outlined m3-button--md" id="btn-scan-pairs" data-m3-ripple><span class="m3-button__label">Scan</span></button>
                <span class="m3-badge m3-badge--large m3-badge--tonal nl-mono" id="pairs-count-pill">{html.escape(pairs_count_txt)}</span>
              </div>
              <div class="m3-banner m3-banner--tonal" role="region" aria-label="Pairs status">
                <div class="m3-banner__content">
                  <p class="m3-banner__message" id="pairs-summary">{html.escape(_format_initial_pairs_summary(pairs_scan))}</p>
                </div>
              </div>
              <p class="m3-body-small nl-muted" style="margin:0;">Structure: <span class="nl-mono">pairs/&lt;creator_id&gt;/pair_01/outlier.mp4 + flop.mp4</span> (add 4+ matched pairs).</p>
            </div>
          </article>
        </section>

        <!-- MODE 4: LOG REAL OUTCOME -->
        <section id="panel-outcome" class="m3-tabs__panel" role="tabpanel" aria-labelledby="tab-outcome" hidden>
          <article class="m3-card m3-card--elevated">
            <div class="m3-card__body nl-card-pad">
              <div class="nl-grid-2">
                {_m3_text_field("input-outcome-inbox-dir", "Inbox Folder (synced)", inbox_val, mono=True)}
                {_m3_text_field("input-outcome-creator", "Creator ID", "SELF_USER")}
              </div>
              <div class="nl-grid-2">
                {_m3_text_field("input-outcome-winner", "Winner Filename", "hook_B.mp4", mono=True)}
                {_m3_text_field("input-outcome-flop", "Flop Filename", "hook_A.mp4", mono=True)}
              </div>
              <div class="nl-grid-2">
                {_m3_text_field("input-outcome-win-views", "Winner Views", "85000", input_type="number", mono=True)}
                {_m3_text_field("input-outcome-flop-views", "Flop Views", "4200", input_type="number", mono=True)}
              </div>
              {_m3_text_field("input-outcome-notes", "Notes", "Stronger Frame-0 clarity and delayed payoff")}
            </div>
          </article>
        </section>
      </div>
    </div>

    <article class="m3-card m3-card--filled">
      <div class="nl-action-bar">
        {_m3_text_field("input-niche", "Niche / Audience", "tech & AI creators")}
        <button type="button" class="m3-button m3-button--filled m3-button--md" id="btn-run" data-m3-ripple>
          <span class="m3-button__label">Run Covers &amp; Thumbnails</span>
        </button>
        <button type="button" class="m3-button m3-button--outlined m3-button--md" id="btn-shutdown-now" data-m3-ripple>
          <span class="m3-button__label">Disconnect VM</span>
        </button>
      </div>
    </article>

    <article class="m3-card m3-card--outlined" id="run-panel" hidden>
      <div class="m3-card__body nl-card-pad">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:var(--md-sys-spacing-2);flex-wrap:wrap;">
          <span class="m3-title-small" id="run-status-text">Idle</span>
          <span class="m3-badge m3-badge--large m3-badge--tonal nl-mono" id="run-mode-pill"></span>
        </div>
        <div class="m3-progress m3-progress--wavy m3-progress--indeterminate" id="run-progress" role="progressbar" aria-label="Running analysis" hidden>
          <div class="m3-progress__linear" aria-hidden="true">
            <div class="m3-progress__active"><svg class="m3-progress__wave-svg" viewBox="0 0 1600 12" width="1600" height="12"><path class="m3-progress__wave-path"/></svg></div>
            <div class="m3-progress__active-secondary"></div>
            <div class="m3-progress__track"><span class="m3-progress__stop"></span></div>
          </div>
        </div>
        <pre class="nl-log-pre" id="run-log"></pre>
        <div id="outputs-card" hidden>
          <div class="m3-label-large" style="margin-block-end:var(--md-sys-spacing-2);">Generated Reports &amp; Files (verified on Drive)</div>
          <div class="nl-out-row" id="outputs-row"></div>
        </div>
        <div class="m3-banner m3-banner--tonal" id="shutdown-banner" role="region" aria-label="Auto disconnect countdown" hidden>
          <div class="m3-banner__content">
            <p class="m3-banner__message" id="shutdown-text">Auto-disconnecting VM in 15s to save CU...</p>
          </div>
          <div class="m3-banner__actions">
            <button type="button" class="m3-button m3-button--text m3-banner__action" id="btn-cancel-shutdown">Keep Runtime Alive</button>
          </div>
        </div>
      </div>
    </article>
  </div>
</div>

<!-- Trailing M3X Settings & Theme Studio Side Sheet -->
<div id="settings-sheet" class="m3-sheet m3-sheet--side m3-sheet--trailing" role="dialog" aria-modal="true" aria-labelledby="settings-sheet-title" hidden>
  <div class="m3-sheet__scrim" aria-hidden="true"></div>
  <div class="m3-sheet__panel">
    <div class="m3-sheet__header">
      <h2 id="settings-sheet-title" class="m3-sheet__title">Settings &amp; Theme</h2>
      <button type="button" class="m3-sheet__close" aria-label="Close settings" data-m3-sheet-close>
        <svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/></svg>
      </button>
    </div>
    <div class="m3-sheet__body nl-card-pad">
      <div class="m3-title-small">Engine Configuration</div>
      {_m3_text_field("input-drive-root", "Drive Root", drive_root_val, mono=True)}
      {_m3_select("select-llm-backend", "input-llm-backend", "LLM Backend", backend_opts, "DEEPSEEK_OFFICIAL_API")}
      {_m3_select("select-deepseek-model", "input-deepseek-model", "DeepSeek Model", ds_opts, "deepseek-flash")}
      <div id="custom-api-fields" hidden style="display:grid;gap:var(--md-sys-spacing-3);">
        {_m3_text_field("input-api-base-url", "OpenAI-Compat Base URL", "https://openrouter.ai/api/v1", mono=True)}
        {_m3_text_field("input-api-model", "Custom API Model", "qwen/qwen3-8b", mono=True)}
      </div>
      {_m3_text_field("input-embed-mb", "HTML Embed Limit (MB)", "28", input_type="number", step="1", mono=True)}
      <div class="nl-switches">
        {_m3_switch("input-enable-vlm", "Frame-0 / End VLM Critique", True)}
        {_m3_switch("input-auto-unassign", "Auto-disconnect VM when finished", True)}
        {_m3_switch("input-unassign-error", "Disconnect VM on error", True)}
        {_m3_switch("input-force-recompute", "Force recompute cache", False)}
      </div>
      <hr class="m3-divider">
      <div class="m3-title-small">Appearance</div>
      <section class="m3-theme-controller" data-m3-theme-controller aria-label="Theme and motion settings"></section>
    </div>
  </div>
</div>

<div class="nl-inline-toast m3-body-medium" id="studio-toast" role="status" aria-live="polite"></div>
<script>{js_block}</script>"""


def build_colab_studio_html(initial_state: Dict[str, Any]) -> str:
    """Wraps the M3X Studio fragment in a standalone HTML5 document for local preview & testing."""
    frag = build_colab_studio_fragment(initial_state)
    return (
        '<!doctype html>\n'
        '<html lang="en" data-m3-theme="dark" data-m3-scheme="baseline" data-m3-motion="expressive">\n'
        '<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<title>NeuroLab Studio</title>\n'
        '<link rel="stylesheet" href="https://m3x.umer.ai/cdn/v1/m3x.min.css">\n'
        '</head>\n'
        '<body style="margin:0;padding:12px;background:var(--md-sys-color-surface);">\n'
        f'{frag}\n'
        '<script src="https://m3x.umer.ai/cdn/v1/m3x.min.js"></script>\n'
        '</body>\n</html>\n'
    )


def launch_colab_studio(drive_root: str = "/content/drive/MyDrive/NeuroLab") -> None:
    """Mounts Drive (if needed), scans folders, registers Colab RPC callbacks, and renders pure M3X fragment."""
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
    display(HTML(build_colab_studio_fragment(initial_state)))
