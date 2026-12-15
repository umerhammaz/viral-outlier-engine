"""Self-contained offline HTML5 'Viral Telemetry War Room' dashboard builder.

Requires zero local server, zero internet connection, zero Gradio/Streamlit, and zero
Colab CU burn after export. Uses pure inline ES6 JS + Dual-Layer HiDPI <canvas> charts
+ native DecompressionStream('deflate') Turbo-Alpha saliency rendering + WebKit-safe
Blob <source> video mounting (immune to Safari Bug #232076 and file:// CORS blocks).
"""

from __future__ import annotations

import base64
import html
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from .colab_runtime import SAFE_ZONES_2026


def _sanitize_json(obj: Any) -> Any:
    """Recursively replaces NaN/Infinity with None so JSON.parse() never crashes."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _safe_json_for_script(obj: Any) -> str:
    """RFC-8259 strict JSON safe for inline <script type='application/json'> embedding."""
    raw = json.dumps(_sanitize_json(obj), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _encode_file_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


_WAR_ROOM_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-m3-theme="dark" data-m3-scheme="ocean" data-m3-motion="expressive">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroLab — Viral Telemetry War Room</title>
<link rel="stylesheet" href="https://m3x.umer.ai/cdn/v1/m3x.min.css">
<style>
/* Domain layout & semantic telemetry tokens layered cleanly over M3X (@layer m3.*) */
:root {
  --bg: var(--md-sys-color-surface, #0B0F14);
  --card: var(--md-sys-color-surface-container-low, #11161F);
  --card-2: var(--md-sys-color-surface-container, #161D29);
  --border: var(--md-sys-color-outline-variant, #263244);
  --text: var(--md-sys-color-on-surface, #E2E8F0);
  --muted: var(--md-sys-color-on-surface-variant, #94A3B8);
  --dim: var(--md-sys-color-outline, #64748B);
  --accent: var(--md-sys-color-primary, #06B6D4);
  --emerald: #10B981;
  --emerald-bg: rgba(16,185,129,0.14);
  --crimson: #EF4444;
  --crimson-bg: rgba(239,68,68,0.15);
  --amber: #F59E0B;
  --amber-bg: rgba(245,158,11,0.15);
  --cyan: var(--md-sys-color-primary, #06B6D4);
  --violet: var(--md-sys-color-tertiary, #8B5CF6);
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0; background: var(--bg); color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  font-size: 13px; line-height: 1.45;
}
.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
.wrap { max-width: 1520px; margin: 0 auto; padding: 12px 18px 40px; }
.wr-appbar-actions { display: flex; align-items: center; gap: 8px; }
.m3-icon { width: 20px; height: 20px; fill: currentColor; flex-shrink: 0; }

/* Executive Top Strip */
.exec-strip {
  display: grid; grid-template-columns: 1.35fr 1fr 1.6fr; gap: 14px;
  padding: 14px 16px; margin-bottom: 10px; align-items: center;
}
.brand-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--text); opacity: 0.75; display: inline-block; margin-right: 6px; }
.winner-badge {
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px;
  background: var(--emerald-bg); border: 1px solid rgba(16,185,129,0.45); color: #059669;
  font-weight: 700; font-size: 12px; max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
[data-m3-theme="dark"] .winner-badge, [data-m3-theme="dark"] .rw-delta, [data-m3-theme="dark"] .cred-ok, [data-m3-theme="dark"] .dm-msg { color: #6EE7B7; }
.submeta { color: var(--muted); font-size: 11px; margin-top: 4px; }
.prob-box { display: flex; align-items: center; gap: 14px; border-left: 1px solid var(--border); border-right: 1px solid var(--border); padding: 0 14px; }
.prob-num { font-size: 30px; font-weight: 800; line-height: 1; color: var(--text); }
.cred-pill { display: inline-block; padding: 3px 8px; border-radius: 6px; font-size: 10.5px; font-weight: 700; letter-spacing: 0.02em; margin-top: 4px; }
.cred-ok { background: var(--emerald-bg); color: #059669; border: 1px solid rgba(16,185,129,0.4); }
.cred-warn { background: var(--amber-bg); color: #B45309; border: 1px solid rgba(245,158,11,0.45); }
[data-m3-theme="dark"] .cred-warn, [data-m3-theme="dark"] .fix-sev-MED { color: #FCD34D; }
.cred-bad { background: var(--crimson-bg); color: #DC2626; border: 1px solid rgba(239,68,68,0.45); }
[data-m3-theme="dark"] .cred-bad, [data-m3-theme="dark"] .fix-sev-HIGH { color: #FCA5A5; }
.fixes-list { display: flex; flex-direction: column; gap: 5px; }
.fix-pill {
  display: flex; align-items: flex-start; gap: 8px; text-align: left; width: 100%;
  background: var(--card-2); border: 1px solid var(--border); border-radius: 8px;
  padding: 6px 9px; color: var(--text); cursor: pointer; font-size: 11.5px; transition: border-color .15s;
}
.fix-pill:hover { border-color: var(--accent); }
.fix-ts { color: var(--accent); font-weight: 700; white-space: nowrap; }
.fix-sev-HIGH { color: #DC2626; font-weight: 700; }
.fix-sev-MED { color: #B45309; font-weight: 700; }
.fix-sev-LOW { color: var(--muted); font-weight: 700; }

/* Nav, Variants & Shortcut Bar */
.nav-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 6px; flex-wrap: wrap; }
.kbd-bar { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; font-size: 10.5px; color: var(--dim); margin: 4px 0 12px; }
kbd { background: var(--card-2); border: 1px solid var(--border); border-bottom-width: 2px; border-radius: 4px; padding: 1px 5px; font-family: var(--mono); font-size: 10px; color: var(--text); }
.panel { display: none; }
.panel.active { display: block; }
.m3-tabs__panel { padding: 12px 0 0; }
.m3-tabs__panel[hidden] { display: none; }
.m3-chip { cursor: pointer; }
.m3-button.active, .m3-button-group__item.active {
  background: var(--md-sys-color-primary-container, rgba(6,182,212,0.18));
  color: var(--md-sys-color-on-primary-container, #67E8F9);
  border-color: var(--accent);
}

/* Deep Autopsy Layout & Stage */
.autopsy-grid { display: grid; grid-template-columns: 348px 1fr; gap: 14px; align-items: start; }
.wr-pad { padding: 13px; }
.card-title { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin: 0 0 8px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.stage-wrap { position: relative; width: 100%; aspect-ratio: 9 / 16; background: #04060A; border-radius: 12px; overflow: hidden; border: 1px solid var(--border); }
.stage-wrap video, .stage-wrap canvas, .stage-wrap svg { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.stage-wrap video, .stage-wrap .proc-bg { object-fit: contain; z-index: 1; }
.stage-wrap .heat-canvas { z-index: 2; pointer-events: none; }
.stage-wrap .hud-svg { z-index: 3; pointer-events: none; }
.ui-coll-pill {
  position: absolute; top: 8px; right: 8px; z-index: 4; pointer-events: none;
  background: rgba(239,68,68,0.92); color: #FFF; font-size: 10.5px; font-weight: 800;
  padding: 3px 8px; border-radius: 6px; letter-spacing: 0.03em; box-shadow: 0 4px 14px rgba(239,68,68,0.45);
  animation: pulseColl 1.2s ease-in-out infinite;
}
@keyframes pulseColl { 0%,100% { opacity: 1; } 50% { opacity: 0.72; } }

.controls-dock { margin-top: 10px; display: flex; flex-direction: column; gap: 8px; }
.ctrl-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
select { background: var(--card-2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 5px 8px; font-size: 11.5px; }

/* Karaoke Surprisal Transcript Strip */
.karaoke-box { margin-top: 10px; background: var(--card-2); border: 1px solid var(--border); border-radius: 10px; padding: 7px 9px; height: 78px; overflow-y: auto; line-height: 1.75; position: relative; }
.kw { display: inline-block; padding: 0 3px; margin: 0 1px; border-radius: 4px; cursor: pointer; font-size: 11.5px; transition: background .1s; }
.kw:hover { background: rgba(6,182,212,0.22); }
.kw-hi { color: #059669; background: rgba(16,185,129,0.14); font-weight: 600; }
[data-m3-theme="dark"] .kw-hi { color: #6EE7B7; }
.kw-mid { color: var(--text); }
.kw-lo { color: var(--dim); }
.kw.active { outline: 1px solid var(--accent); background: rgba(6,182,212,0.26); }

.kpi-mini-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 10px; }
.kpi-mini { background: var(--card-2); border: 1px solid var(--border); border-radius: 8px; padding: 6px 8px; }
.kpi-mini .k { font-size: 10px; color: var(--dim); text-transform: uppercase; }
.kpi-mini .v { font-size: 14px; font-weight: 700; color: var(--text); }

/* Telemetry Tracks */
.tracks-col { display: flex; flex-direction: column; gap: 10px; }
.track-card { padding: 9px 12px 10px; }
.track-head { display: flex; justify-content: space-between; align-items: center; font-size: 11px; margin-bottom: 4px; color: var(--muted); gap: 8px; flex-wrap: wrap; }
.track-head strong { color: var(--text); font-size: 11.5px; }
.track-legend { display: flex; gap: 10px; font-size: 10.5px; flex-wrap: wrap; }
.lg-dot { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 4px; }
.track-canvas-box { position: relative; width: 100%; height: 112px; cursor: crosshair; touch-action: none; user-select: none; }
.track-canvas-box canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
#tooltip { position: fixed; display: none; pointer-events: none; z-index: 999; background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 11px; color: var(--text); box-shadow: 0 10px 26px rgba(0,0,0,0.45); max-width: 280px; }

/* Hook Rewrites, Duel, Council & Calibration Domain Grids */
.rw-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 10px; }
.rw-card { background: var(--card-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 11px; display: flex; flex-direction: column; gap: 5px; }
.rw-head { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.rw-arch { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent); }
.rw-delta { font-size: 10.5px; font-weight: 700; padding: 2px 6px; border-radius: 5px; background: var(--emerald-bg); color: #059669; }
.rw-script { font-size: 13px; font-weight: 700; color: var(--text); }
.delta-pos { color: #059669; font-weight: 700; }
[data-m3-theme="dark"] .delta-pos { color: #34D399; }
.delta-neg { color: #DC2626; font-weight: 700; }
[data-m3-theme="dark"] .delta-neg { color: #F87171; }
.duel-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin-bottom: 14px; }
.duel-stage-card { padding: 10px; }
.duel-stage-card.winner { border: 1px solid var(--emerald); box-shadow: 0 0 0 1px rgba(16,185,129,0.28); }
.duel-stage-card .stage-wrap { max-width: 290px; margin: 0 auto; }
.council-top { display: grid; grid-template-columns: 1.1fr 1fr; gap: 14px; margin-bottom: 14px; }
.dm-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 8px; }
.dm-card { background: var(--card-2); border: 1px solid rgba(16,185,129,0.35); border-radius: 10px; padding: 9px 10px; }
.dm-msg { font-size: 14px; font-weight: 700; color: #059669; margin: 3px 0; }
.swipe-row { display: flex; gap: 8px; align-items: baseline; padding: 6px 0; border-bottom: 1px solid var(--border); }
.swipe-row:last-child { border-bottom: none; }
.ts-chip { background: var(--md-sys-color-primary-container, rgba(6,182,212,0.14)); border: 1px solid var(--accent); color: var(--md-sys-color-on-primary-container, #67E8F9); border-radius: 6px; padding: 1px 6px; font-size: 10.5px; cursor: pointer; font-weight: 700; }
.cal-grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 14px; }
.w-bar-row { display: grid; grid-template-columns: 225px 1fr 64px; gap: 8px; align-items: center; margin-bottom: 6px; font-size: 11px; }
.w-bar-track { position: relative; height: 12px; background: var(--card-2); border-radius: 4px; overflow: hidden; }
.w-bar-mid { position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: var(--dim); }
.w-bar-fill { position: absolute; top: 1px; bottom: 1px; border-radius: 3px; }
.metric-tiles { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
.metric-tile { background: var(--card-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
.metric-tile .label { font-size: 10.5px; color: var(--dim); text-transform: uppercase; }
.metric-tile .val { font-size: 22px; font-weight: 800; margin-top: 2px; color: var(--text); }
.wr-table-plain { width: 100%; border-collapse: collapse; font-size: 11.5px; }
.wr-table-plain th, .wr-table-plain td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }

@media (max-width: 1060px) {
  .exec-strip { grid-template-columns: 1fr; }
  .prob-box { border: none; padding: 4px 0; }
  .autopsy-grid, .council-top, .cal-grid { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<header class="m3-app-bar m3-app-bar--sticky">
  <div class="m3-app-bar__row">
    <h1 class="m3-app-bar__title" style="display:flex;align-items:center;font-size:15px;font-weight:700;letter-spacing:0.02em;">
      <span class="brand-dot"></span>NeuroLab · Viral Telemetry War Room
    </h1>
    <div class="m3-app-bar__trailing wr-appbar-actions">
      <button type="button" class="m3-button m3-button--tonal m3-button--xs" id="btn-export-md" title="Download editor-ready cut list Markdown">
        <span class="m3-button__label">⬇ Export Cut-List (.md)</span>
      </button>
      <button type="button" class="m3-icon-button m3-icon-button--tonal" data-m3-sheet-open="#appearance-sheet" aria-label="Appearance settings">
        <svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3a9 9 0 0 0 0 18c.83 0 1.5-.67 1.5-1.5 0-.39-.15-.74-.39-1.01-.23-.26-.38-.61-.38-.99 0-.83.67-1.5 1.5-1.5H16c2.76 0 5-2.24 5-5 0-4.42-4.03-8-9-8z"/></svg>
      </button>
    </div>
  </div>
</header>

<div class="wrap">
  <article class="m3-card m3-card--elevated exec-strip">
    <div>
      <div id="exec-winner"></div>
      <div class="submeta" id="exec-submeta"></div>
    </div>
    <div class="prob-box">
      <div>
        <div class="submeta" style="margin:0 0 2px">Outlier Win Prob vs Flop Median</div>
        <div class="prob-num mono" id="exec-prob">--%</div>
      </div>
      <div>
        <div id="exec-cred-pill" class="cred-pill cred-warn">UNCALIBRATED</div>
        <div class="submeta" id="exec-cred-sub"></div>
      </div>
    </div>
    <div>
      <div class="card-title" style="margin-bottom:5px">Top 3 Surgical Timestamped Fixes (click to seek)</div>
      <div class="fixes-list" id="exec-fixes"></div>
    </div>
  </article>

  <div class="m3-tabs" id="war-room-tabs">
    <div class="nav-row">
      <div class="m3-tabs__tablist" role="tablist" aria-label="War Room views">
        <button type="button" id="tab-autopsy" class="m3-tabs__tab m3-state-layer tab-btn is-active active" role="tab" aria-selected="true" aria-controls="panel-autopsy" data-tab="autopsy" tabindex="0"><span class="m3-tabs__content">Deep Autopsy</span></button>
        <button type="button" id="tab-duel" class="m3-tabs__tab m3-state-layer tab-btn" role="tab" aria-selected="false" aria-controls="panel-duel" data-tab="duel" tabindex="-1"><span class="m3-tabs__content">A/B/C Hook Duel</span></button>
        <button type="button" id="tab-council" class="m3-tabs__tab m3-state-layer tab-btn" role="tab" aria-selected="false" aria-controls="panel-council" data-tab="council" tabindex="-1"><span class="m3-tabs__content">12-Persona Council</span></button>
        <button type="button" id="tab-calibration" class="m3-tabs__tab m3-state-layer tab-btn" role="tab" aria-selected="false" aria-controls="panel-calibration" data-tab="calibration" tabindex="-1"><span class="m3-tabs__content">Niche Calibration</span></button>
        <span class="m3-tabs__indicator" aria-hidden="true"></span>
      </div>
      <div class="m3-chip-group" role="group" aria-label="Video variants" id="variant-pills"></div>
    </div>

    <div class="kbd-bar">
      <span><kbd>Space</kbd> Play/Pause</span>
      <span><kbd>←</kbd>/<kbd>→</kbd> ±1f (<kbd>Shift</kbd> ±1s)</span>
      <span><kbd>H</kbd> Heatmap</span>
      <span><kbd>Z</kbd> Hook Zoom</span>
      <span><kbd>L</kbd> 0–5s Loop</span>
      <span><kbd>1</kbd>–<kbd>4</kbd> Tabs</span>
    </div>

    <div class="m3-tabs__panels">
      <!-- TAB 1: DEEP AUTOPSY -->
      <section id="panel-autopsy" class="m3-tabs__panel panel active" role="tabpanel" aria-labelledby="tab-autopsy">
        <div class="autopsy-grid">
          <article class="m3-card m3-card--elevated wr-pad">
            <div class="card-title">
              <span id="stage-filename">Variant A</span>
              <span class="mono" id="time-readout" style="color:var(--accent)">0:00.0 / 0:00.0</span>
            </div>
            <div class="stage-wrap" id="main-stage">
              <video id="main-video" playsinline preload="auto"></video>
              <canvas id="main-proc-bg" class="proc-bg" width="360" height="640" style="display:none"></canvas>
              <canvas id="main-heat" class="heat-canvas" width="360" height="640"></canvas>
              <svg id="main-hud" class="hud-svg" viewBox="0 0 1080 1920" preserveAspectRatio="none"></svg>
              <div id="ui-coll-pill" class="ui-coll-pill mono" style="display:none"></div>
            </div>
            <div class="controls-dock">
              <div class="ctrl-row">
                <button type="button" class="m3-button m3-button--filled m3-button--xs" id="btn-play">▶ Play</button>
                <button type="button" class="m3-button m3-button--tonal m3-button--xs" id="btn-step-back" title="-1 frame (-1/24s)">◀ -1f</button>
                <button type="button" class="m3-button m3-button--tonal m3-button--xs" id="btn-step-fwd" title="+1 frame (+1/24s)">+1f ▶</button>
                <button type="button" class="m3-button m3-button--outlined m3-button--xs" id="btn-speed-half">0.5×</button>
                <button type="button" class="m3-button m3-button--outlined m3-button--xs" id="btn-speed-quarter">0.25×</button>
                <button type="button" class="m3-button m3-button--outlined m3-button--xs" id="btn-loop-hook">0–5s Loop</button>
              </div>
              <div class="m3-slider" id="heat-slider-wrap" data-m3-slider data-unit="%">
                <div class="m3-slider__header">
                  <label class="m3-slider__label" for="heat-opacity" style="font-size:11px;color:var(--muted)">Heatmap Opacity</label>
                  <span class="m3-slider__output mono" id="heat-pct" aria-hidden="true" style="font-size:11px">65%</span>
                </div>
                <div class="m3-slider__control">
                  <input class="m3-slider__native" id="heat-opacity" type="range" min="0" max="100" value="65">
                  <div class="m3-slider__track-wrap" aria-hidden="true">
                    <div class="m3-slider__track m3-slider__active"></div>
                    <div class="m3-slider__track m3-slider__inactive--end"></div>
                    <div class="m3-slider__thumb"><span class="m3-slider__handle"></span><span class="m3-slider__value-label">65%</span></div>
                  </div>
                </div>
              </div>
              <div id="sal-warn" class="submeta" style="display:none;color:var(--amber);margin:0"></div>
              <div class="ctrl-row">
                <select id="heat-mode">
                  <option value="thermal">Thermal (Turbo-Alpha)</option>
                  <option value="collision">UI-Collision Only</option>
                </select>
                <select id="hud-platform">
                  <option value="UNIVERSAL">HUD: Universal</option>
                  <option value="TIKTOK">HUD: TikTok</option>
                  <option value="IG_REELS">HUD: IG Reels</option>
                  <option value="YT_SHORTS">HUD: YT Shorts</option>
                  <option value="OFF">HUD: Off</option>
                </select>
              </div>
            </div>
            <div class="card-title" style="margin:10px 0 3px"><span>Surprisal Karaoke Transcript</span><span style="color:var(--emerald);font-size:9.5px">Green &ge;9b · click word</span></div>
            <div class="karaoke-box" id="karaoke-strip"></div>
            <div class="kpi-mini-grid" id="mini-kpis"></div>
          </article>

          <div class="tracks-col">
            <article class="m3-card m3-card--filled" style="padding:8px 12px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
              <div style="font-size:11.5px;color:var(--muted)">Click or drag any track to frame-seek · Hover for live readout</div>
              <div class="m3-button-group m3-button-group--connected m3-button-group--xs" role="group" aria-label="Timeline zoom">
                <button type="button" class="m3-button-group__item" id="btn-hook-zoom">Hook Zoom (0–5s)</button>
                <button type="button" class="m3-button-group__item active" id="btn-full-zoom">Full Timeline</button>
              </div>
            </article>

            <article class="m3-card m3-card--elevated track-card">
              <div class="track-head">
                <strong>1. JEPA Semantic Surprise vs. Pixel Chaos</strong>
                <div class="track-legend">
                  <span><i class="lg-dot" style="background:var(--emerald)"></i>Semantic Surprise</span>
                  <span><i class="lg-dot" style="background:#94A3B8"></i>Pixel Chaos</span>
                  <span><i class="lg-dot" style="background:var(--crimson)"></i>Sensory Spam Band</span>
                </div>
              </div>
              <div class="track-canvas-box" data-track="0"><canvas class="data-c"></canvas><canvas class="play-c"></canvas></div>
            </article>

            <article class="m3-card m3-card--elevated track-card">
              <div class="track-head">
                <strong>2. Visual Clarity &amp; Processing Friction</strong>
                <div class="track-legend">
                  <span><i class="lg-dot" style="background:var(--cyan)"></i>Clarity (0–100)</span>
                  <span><i class="lg-dot" style="background:var(--amber)"></i>OCR Load &gt;180 WPM</span>
                  <span><i class="lg-dot" style="background:var(--crimson)"></i>UI Collision %</span>
                </div>
              </div>
              <div class="track-canvas-box" data-track="1"><canvas class="data-c"></canvas><canvas class="play-c"></canvas></div>
            </article>

            <article class="m3-card m3-card--elevated track-card">
              <div class="track-head">
                <strong>3. Curiosity Debt (Open-Loop Ladder)</strong>
                <div class="track-legend">
                  <span><i class="lg-dot" style="background:var(--violet)"></i>Active Loop Stakes</span>
                  <span><i class="lg-dot" style="background:var(--crimson)"></i>Swipe Exit-Ramp (Debt = 0)</span>
                </div>
              </div>
              <div class="track-canvas-box" data-track="2"><canvas class="data-c"></canvas><canvas class="play-c"></canvas></div>
            </article>

            <article class="m3-card m3-card--elevated track-card">
              <div class="track-head">
                <strong>4. Visual–Verbal Tension, Audio RMS &amp; Shot Cuts</strong>
                <div class="track-legend">
                  <span><i class="lg-dot" style="background:var(--violet)"></i>Tension</span>
                  <span><i class="lg-dot" style="background:#64748B"></i>Audio RMS</span>
                  <span><i class="lg-dot" style="background:var(--crimson)"></i>Dead Air</span>
                  <span><i class="lg-dot" style="background:var(--amber)"></i>Shot Cuts</span>
                </div>
              </div>
              <div class="track-canvas-box" data-track="3"><canvas class="data-c"></canvas><canvas class="play-c"></canvas></div>
            </article>

            <article class="m3-card m3-card--outlined wr-pad" id="hook-rewrites-card" style="display:none">
              <div class="card-title"><span>AI Surgical 0–3s Hook Rewrites (Surprisal Verified)</span><span class="mono" id="rw-meta"></span></div>
              <div class="rw-grid" id="hook-rewrites-list"></div>
            </article>

            <article class="m3-card m3-card--elevated wr-pad">
              <div class="card-title"><span>Extracted Open Loops (Whisper-Grounded)</span><span class="mono" id="loop-summary"></span></div>
              <div class="m3-table-container m3-table-container--sticky" tabindex="0" role="region" aria-label="Extracted open loops">
                <table class="m3-table m3-table--compact m3-table--sticky-header wr-table-plain">
                  <thead><tr><th scope="col">ID</th><th scope="col">Type</th><th scope="col">Open</th><th scope="col">Close</th><th scope="col">Stakes</th><th scope="col">Viewer Question</th></tr></thead>
                  <tbody id="loops-tbody"></tbody>
                </table>
              </div>
            </article>
          </div>
        </div>
      </section>

      <!-- TAB 2: A/B/C HOOK DUEL -->
      <section id="panel-duel" class="m3-tabs__panel panel" role="tabpanel" aria-labelledby="tab-duel" hidden>
        <div id="duel-single-banner" class="m3-banner m3-banner--tonal" role="region" aria-label="Hook Duel tip" style="display:none;margin-bottom:12px;">
          <div class="m3-banner__content">
            <p class="m3-banner__message">Drop 2–3 hook edits (e.g. <code class="mono">hook_A.mp4</code>, <code class="mono">hook_B.mp4</code>) into <code class="mono">/MyDrive/NeuroLab/inbox/</code> to unlock frame-locked side-by-side Hook Duel mode. Showing Variant A vs. Outlier Benchmarks below.</p>
          </div>
        </div>
        <article class="m3-card m3-card--filled wr-pad" style="margin-bottom:12px">
          <div class="ctrl-row" style="justify-content:space-between">
            <div class="ctrl-row">
              <button type="button" class="m3-button m3-button--filled m3-button--xs" id="duel-play">▶ Sync Play All</button>
              <button type="button" class="m3-button m3-button--outlined m3-button--xs" id="duel-half">0.5× Slow-Mo</button>
              <button type="button" class="m3-button m3-button--outlined m3-button--xs" id="duel-hook-loop">0–5s Hook Loop</button>
              <span class="mono" id="duel-clock" style="color:var(--accent);margin-left:8px">0:00.0</span>
            </div>
            <div class="ctrl-row" id="duel-audio-solo"></div>
          </div>
        </article>
        <div class="duel-grid" id="duel-stages"></div>
        <article class="m3-card m3-card--elevated wr-pad">
          <div class="card-title" id="duel-table-title">Side-by-Side Metric Delta Table (vs Variant A)</div>
          <div class="m3-table-container m3-table-container--sticky" tabindex="0" role="region" aria-label="Metric delta comparison">
            <table class="m3-table m3-table--compact m3-table--sticky-header wr-table-plain" id="duel-table"></table>
          </div>
        </article>
      </section>

      <!-- TAB 3: 12-PERSONA TAIL COUNCIL -->
      <section id="panel-council" class="m3-tabs__panel panel" role="tabpanel" aria-labelledby="tab-council" hidden>
        <div class="council-top">
          <article class="m3-card m3-card--elevated wr-pad">
            <div class="card-title"><span>Emotional Arousal Tail Distribution (−2 to +2)</span><span id="bimodal-badge" class="cred-pill cred-warn"></span></div>
            <canvas id="arousal-hist" style="width:100%;height:200px;display:block"></canvas>
            <div class="kpi-mini-grid" id="council-kpis" style="margin-top:8px"></div>
          </article>
          <article class="m3-card m3-card--elevated wr-pad">
            <div class="card-title">Verified 3–7 Word DM-Send Messages (Anti-Sycophancy Gate Passed)</div>
            <div class="dm-grid" id="dm-cards"></div>
          </article>
        </div>
        <div class="council-top">
          <article class="m3-card m3-card--elevated wr-pad">
            <div class="card-title">Swipe-Away Autopsy (click timestamp to jump)</div>
            <div id="swipe-feed"></div>
          </article>
          <article class="m3-card m3-card--elevated wr-pad">
            <div class="card-title">Comment-Debate Triggers</div>
            <div id="debate-feed"></div>
          </article>
        </div>
      </section>

      <!-- TAB 4: NICHE CALIBRATION -->
      <section id="panel-calibration" class="m3-tabs__panel panel" role="tabpanel" aria-labelledby="tab-calibration" hidden>
        <div id="cal-container"></div>
      </section>
    </div>
  </div>
</div>

<!-- Trailing Theme Studio Side Sheet (M3X Theme Controller) -->
<div id="appearance-sheet" class="m3-sheet m3-sheet--side m3-sheet--trailing" role="dialog" aria-modal="true" aria-labelledby="sheet-title" hidden>
  <div class="m3-sheet__scrim" aria-hidden="true"></div>
  <div class="m3-sheet__panel">
    <div class="m3-sheet__header">
      <h2 id="sheet-title" class="m3-sheet__title">Appearance</h2>
      <button type="button" class="m3-sheet__close" aria-label="Close" data-m3-sheet-close>✕</button>
    </div>
    <div class="m3-sheet__body">
      <section class="m3-theme-controller" data-m3-theme-controller aria-label="Theme and motion settings"></section>
    </div>
  </div>
</div>

<div id="tooltip" class="mono"></div>

__MEDIA_SCRIPTS__
<script id="payload-json" type="application/json">__PAYLOAD_JSON__</script>
<script src="https://m3x.umer.ai/cdn/v1/m3x.min.js"></script>
<script>
(() => {
  if (window.M3X) {
    try { window.M3X.initTheme(); window.M3X.init(); } catch (_e) {}
  }
  const DATA = JSON.parse(document.getElementById('payload-json').textContent);
  const SAFE_ZONES = DATA.safe_zones;
  const VIDEOS = DATA.videos || [];
  const CAL = DATA.calibration;
  if (!VIDEOS.length) {
    document.getElementById('exec-winner').textContent = 'No video telemetry loaded.';
    return;
  }

  // XSS-safe escaping & numeric guards
  const ESC_MAP = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, ch => ESC_MAP[ch]);
  }
  function safeNum(v, fb = 0) {
    const n = Number(v);
    return Number.isFinite(n) ? n : fb;
  }
  function safeSev(s) {
    return (s === 'HIGH' || s === 'MED' || s === 'LOW') ? s : 'MED';
  }
  function variantLabel(i) {
    return i < 26 ? String.fromCharCode(65 + i) : 'V' + (i + 1);
  }
  function fmtTime(t) {
    const tenths = Math.round(Math.max(0, safeNum(t, 0)) * 10);
    const mins = Math.floor(tenths / 600);
    const secs = ((tenths % 600) / 10).toFixed(1).padStart(4, '0');
    return `${mins}:${secs}`;
  }
  function copyText(str, btn) {
    const flash = () => {
      if (window.M3X && typeof window.M3X.toast === 'function') {
        window.M3X.toast({ message: 'Copied hook script to clipboard!' });
      }
      if (!btn) return;
      const prev = btn.textContent;
      btn.textContent = '✓ Copied!';
      setTimeout(() => { btn.textContent = prev; }, 1400);
    };
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      navigator.clipboard.writeText(str).then(flash).catch(() => fallbackCopy(str, flash));
    } else {
      fallbackCopy(str, flash);
    }
  }
  function fallbackCopy(str, onDone) {
    const ta = document.createElement('textarea');
    ta.value = str;
    ta.style.position = 'fixed';
    ta.style.left = '-9999px';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); } catch (_e) {}
    document.body.removeChild(ta);
    onDone();
  }

  // 256-entry Turbo-inspired RGBA lookup table
  function buildTurboLut() {
    const stops = [
      [0.00, [48, 18, 59]], [0.20, [70, 107, 227]], [0.40, [40, 188, 235]],
      [0.58, [164, 252, 60]], [0.78, [251, 126, 33]], [1.00, [122, 4, 3]]
    ];
    const lut = new Uint8ClampedArray(256 * 4);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let a = stops[0], b = stops[stops.length - 1];
      for (let s = 0; s < stops.length - 1; s++) {
        if (t >= stops[s][0] && t <= stops[s + 1][0]) { a = stops[s]; b = stops[s + 1]; break; }
      }
      const f = (t - a[0]) / Math.max(1e-6, b[0] - a[0]);
      lut[i * 4] = Math.round(a[1][0] + (b[1][0] - a[1][0]) * f);
      lut[i * 4 + 1] = Math.round(a[1][1] + (b[1][1] - a[1][1]) * f);
      lut[i * 4 + 2] = Math.round(a[1][2] + (b[1][2] - a[1][2]) * f);
      lut[i * 4 + 3] = 255;
    }
    return lut;
  }
  const TURBO_LUT = buildTurboLut();

  // Hoisted Global State (no Temporal Dead Zone)
  let activeTab = 'autopsy';
  let activeIdx = 0;
  let hookZoom = false;
  let heatOpacity = 0.65;
  let lastNonZeroHeatOpacity = 0.65;
  let heatMode = 'thermal';
  let hudPlatform = DATA.target_platform || 'UNIVERSAL';
  let hookLoop = false;
  let duelHookLoop = false;
  let soloIdx = 0;
  let virtualPlaying = false;
  let virtualSpeed = 1.0;
  let virtualTime = 0;
  let duelPlayers = [];
  let duelMasterIdx = 0;
  let duelVirtualPlaying = false;
  let duelVirtualTime = 0;
  let duelSpeed = 1.0;
  let lastWallMs = 0;
  let draggingTrack = false;
  let lastKaraokeIdx = -1;
  let resizeRaf = 0;
  let currentRewriteTexts = [];
  let karaokeWords = [];

  const blobUrlCache = new Map();
  const salCache = new Map();
  const salPromiseCache = new Map();
  const maskCache = new Map();

  window.addEventListener('pagehide', () => {
    blobUrlCache.forEach(u => URL.revokeObjectURL(u));
    blobUrlCache.clear();
  }, { once: true });

  function getInlineBlobUrl(idx) {
    if (blobUrlCache.has(idx)) return blobUrlCache.get(idx);
    const el = document.getElementById('mp4-v' + idx);
    if (!el) return null;
    const b64 = el.textContent.replace(/\s+/g, '');
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const url = URL.createObjectURL(new Blob([bytes], { type: 'video/mp4' }));
    blobUrlCache.set(idx, url);
    return url;
  }

  // Cached Blob <source> video mounting (WebKit Bug #232076 safe, zero ObjectURL leaks)
  function mountVideo(videoEl, vObj, idx, bgCanvas, desiredRate = 1.0) {
    videoEl.pause();
    let srcUrl = null;
    if (vObj.media_mode === 'inline') srcUrl = getInlineBlobUrl(idx);
    else if (vObj.media_mode === 'external' && vObj.external_src) srcUrl = vObj.external_src;

    videoEl.innerHTML = '';
    videoEl.removeAttribute('src');
    if (srcUrl) {
      const src = document.createElement('source');
      src.type = 'video/mp4';
      src.src = srcUrl;
      videoEl.appendChild(src);
      videoEl.load();
      videoEl.playbackRate = desiredRate;
      videoEl.addEventListener('loadedmetadata', () => { videoEl.playbackRate = desiredRate; }, { once: true });
      videoEl.style.display = 'block';
      if (bgCanvas) bgCanvas.style.display = 'none';
      return true;
    }
    videoEl.load();
    videoEl.style.display = 'none';
    if (bgCanvas) bgCanvas.style.display = 'block';
    return false;
  }

  function ensureSaliency(idx) {
    if (salCache.has(idx)) return Promise.resolve(salCache.get(idx));
    if (salPromiseCache.has(idx)) return salPromiseCache.get(idx);
    const sp = VIDEOS[idx].saliency_pack;
    if (!sp || !sp.saliency_grid_b64) return Promise.resolve(null);
    if (typeof DecompressionStream === 'undefined') {
      const wEl = document.getElementById('sal-warn');
      if (wEl) { wEl.style.display = 'block'; wEl.textContent = 'Browser lacks DecompressionStream — heatmaps disabled.'; }
      return Promise.resolve(null);
    }
    const p = (async () => {
      try {
        const bin = atob(sp.saliency_grid_b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
        const flat = new Uint8Array(await new Response(stream).arrayBuffer());
        const w = sp.saliency_w || 36;
        const h = sp.saliency_h || 64;
        const actualFrames = Math.max(1, Math.min(sp.saliency_frames || 1, Math.floor(flat.length / (w * h))));
        const out = { idx, flat, w, h, fps: sp.saliency_fps || 6, frames: actualFrames };
        salCache.set(idx, out);
        return out;
      } catch (_e) {
        return null;
      } finally {
        salPromiseCache.delete(idx);
      }
    })();
    salPromiseCache.set(idx, p);
    return p;
  }

  function getHardMaskFlat(platform, w, h) {
    const key = platform + ':' + w + 'x' + h;
    if (maskCache.has(key)) return maskCache.get(key);
    const mask = new Uint8Array(w * h);
    const spec = SAFE_ZONES.platforms[platform] || SAFE_ZONES.platforms.UNIVERSAL;
    for (const m of (spec.hard_masks_px || [])) {
      const [x0, y0, x1, y1] = m.norm;
      const ys = Math.round(y0 * h), ye = Math.round(y1 * h);
      const xs = Math.round(x0 * w), xe = Math.round(x1 * w);
      for (let y = ys; y < ye; y++) {
        for (let x = xs; x < xe; x++) {
          if (y >= 0 && y < h && x >= 0 && x < w) mask[y * w + x] = 1;
        }
      }
    }
    maskCache.set(key, mask);
    return mask;
  }

  // Main-thread reusable scratch canvas + ImageData (zero 60fps GC churn!)
  const offCanvas = document.createElement('canvas');
  offCanvas.width = 36; offCanvas.height = 64;
  const offCtx = offCanvas.getContext('2d');
  let offImg = offCtx.createImageData(36, 64);

  function renderHeatmap(tSec, sal, canvasEl, force = false) {
    if (!canvasEl) return;
    if (!sal || heatOpacity <= 0.01) {
      if (canvasEl._heatKey !== 'EMPTY') {
        canvasEl.getContext('2d').clearRect(0, 0, canvasEl.width, canvasEl.height);
        canvasEl._heatKey = 'EMPTY';
      }
      return;
    }
    const fIdx = Math.max(0, Math.min(sal.frames - 1, Math.floor(tSec * sal.fps)));
    const colOnly = (heatMode === 'collision');
    const maskPlat = colOnly ? (hudPlatform === 'OFF' ? 'UNIVERSAL' : hudPlatform) : '';
    const key = `${sal.idx}|${fIdx}|${heatMode}|${heatOpacity.toFixed(2)}|${maskPlat}`;
    if (!force && canvasEl._heatKey === key) return;
    canvasEl._heatKey = key;

    if (offCanvas.width !== sal.w || offCanvas.height !== sal.h) {
      offCanvas.width = sal.w; offCanvas.height = sal.h;
      offImg = offCtx.createImageData(sal.w, sal.h);
    }
    const nPx = sal.w * sal.h;
    const base = fIdx * nPx;
    const px = offImg.data;
    const hMask = colOnly ? getHardMaskFlat(maskPlat, sal.w, sal.h) : null;

    for (let i = 0; i < nPx; i++) {
      const v = sal.flat[base + i];
      const p = i << 2;
      if (v < 24 || (colOnly && !hMask[i])) { px[p + 3] = 0; continue; }
      if (colOnly) {
        px[p] = 239; px[p + 1] = 68; px[p + 2] = 68;
      } else {
        const l = v << 2;
        px[p] = TURBO_LUT[l]; px[p + 1] = TURBO_LUT[l + 1]; px[p + 2] = TURBO_LUT[l + 2];
      }
      px[p + 3] = Math.round(((v - 24) / 231) * 235 * heatOpacity);
    }
    offCtx.putImageData(offImg, 0, 0);
    const ctx = canvasEl.getContext('2d');
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(offCanvas, 0, 0, canvasEl.width, canvasEl.height);
  }

  function renderProceduralFrame(canvasEl, vObj, tSec) {
    if (!canvasEl || canvasEl.style.display === 'none') return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const tw = Math.round(360 * dpr), th = Math.round(640 * dpr);
    if (canvasEl.width !== tw || canvasEl.height !== th) {
      canvasEl.width = tw; canvasEl.height = th;
    }
    const ctx = canvasEl.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = 360, h = 640;
    ctx.fillStyle = '#070B12'; ctx.fillRect(0, 0, w, h);
    const row = getRowAt(vObj, tSec);
    const gx = safeNum(row.gaze_centroid_x, 0.5), gy = safeNum(row.gaze_centroid_y, 0.42);
    const g = ctx.createRadialGradient(w * gx, h * gy, 18, w * 0.5, h * 0.45, h * 0.6);
    g.addColorStop(0, 'rgba(30,64,95,0.55)'); g.addColorStop(1, 'rgba(5,8,14,0.98)');
    ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(148,163,184,0.08)'; ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 60) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
    for (let y = 0; y < h; y += 60) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

    ctx.strokeStyle = 'rgba(6,182,212,0.85)'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(gx * w, gy * h, 18, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(gx * w, gy * h, 4, 0, Math.PI * 2); ctx.fillStyle = '#67E8F9'; ctx.fill();

    ctx.fillStyle = 'rgba(15,23,42,0.82)'; ctx.fillRect(14, h * 0.17, w - 28, 62);
    ctx.strokeStyle = 'rgba(51,65,85,0.9)'; ctx.strokeRect(14, h * 0.17, w - 28, 62);
    ctx.fillStyle = '#94A3B8'; ctx.font = 'bold 10.5px ui-monospace, monospace';
    ctx.fillText('SYNTHETIC PREVIEW STAGE (NO MP4 EMBEDDED)', 24, h * 0.17 + 22, w - 48);
    ctx.fillStyle = '#E2E8F0'; ctx.font = 'bold 13px sans-serif';
    ctx.fillText(`${vObj.video_metadata.filename || 'clip'}  ·  t=${tSec.toFixed(1)}s`, 24, h * 0.17 + 46, w - 48);

    const tx = row.transcript_window_3s || '';
    if (tx) {
      ctx.fillStyle = 'rgba(9,12,16,0.78)'; ctx.fillRect(20, h * 0.56, w - 40, 48);
      ctx.fillStyle = '#F8FAFC'; ctx.font = 'bold 13px sans-serif'; ctx.textAlign = 'center';
      ctx.fillText(String(tx).slice(0, 40), w / 2, h * 0.56 + 29, w - 52);
      ctx.textAlign = 'left';
    }
  }

  // Namespaced <pattern id="szHatch-..."> fixes vanished Duel Tab hatching!
  function renderSafeZoneHUD(svgEl, platform) {
    if (!svgEl) return;
    if (platform === 'OFF') { svgEl.innerHTML = ''; return; }
    const spec = SAFE_ZONES.platforms[platform] || SAFE_ZONES.platforms.UNIVERSAL;
    const patId = 'szHatch-' + (svgEl.id || 'hud');
    let out = `<defs><pattern id="${esc(patId)}" width="24" height="24" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">`
      + '<line x1="0" y1="0" x2="0" y2="24" stroke="rgba(239,68,68,0.42)" stroke-width="5"/></pattern></defs>';
    for (const m of (spec.hard_masks_px || [])) {
      const [x0, y0, x1, y1] = m.rect;
      out += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="url(#${esc(patId)})" stroke="rgba(239,68,68,0.65)" stroke-width="3"/>`;
    }
    for (const m of (spec.caution_masks_px || [])) {
      const [x0, y0, x1, y1] = m.rect;
      out += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="rgba(245,158,11,0.16)" stroke="rgba(245,158,11,0.6)" stroke-width="2" stroke-dasharray="14 10"/>`;
    }
    const [sx0, sy0, sx1, sy1] = spec.safe_rect_px;
    out += `<rect x="${sx0}" y="${sy0}" width="${sx1 - sx0}" height="${sy1 - sy0}" fill="none" stroke="rgba(16,185,129,0.85)" stroke-width="4" stroke-dasharray="18 10"/>`;
    out += `<text x="${sx0 + 18}" y="${sy0 + 36}" fill="#6EE7B7" font-size="28" font-family="ui-monospace,monospace" font-weight="700">${esc(spec.label.toUpperCase())} SAFE ZONE</text>`;
    svgEl.innerHTML = out;
  }

  function getRowAt(vObj, tSec) {
    const tl = vObj.timeline || [];
    if (!tl.length) return {};
    return tl[Math.max(0, Math.min(tl.length - 1, Math.floor(tSec)))];
  }
  function getClipDur(vObj) {
    return Math.max(1, safeNum((vObj.video_metadata && vObj.video_metadata.duration_sec) || (vObj.timeline || []).length, 1));
  }
  function getTimeBounds(vObj) {
    const dur = getClipDur(vObj);
    return hookZoom ? [0, Math.min(5, dur)] : [0, dur];
  }

  const mainVideo = document.getElementById('main-video');
  const mainBg = document.getElementById('main-proc-bg');
  const mainHeat = document.getElementById('main-heat');
  const mainHud = document.getElementById('main-hud');
  const uiCollPill = document.getElementById('ui-coll-pill');
  let mainHasMp4 = false;

  function syncMainPlayBtn() {
    const playing = mainHasMp4 ? (!mainVideo.paused && !mainVideo.ended) : virtualPlaying;
    document.getElementById('btn-play').textContent = playing ? '⏸ Pause' : '▶ Play';
  }
  mainVideo.addEventListener('play', syncMainPlayBtn);
  mainVideo.addEventListener('pause', syncMainPlayBtn);
  mainVideo.addEventListener('ended', () => { syncMainPlayBtn(); });

  function pauseMain() {
    if (mainHasMp4) mainVideo.pause();
    virtualPlaying = false;
    syncMainPlayBtn();
  }
  function pauseDuel() {
    duelPlayers.forEach(p => { if (p.hasMp4) p.video.pause(); });
    duelVirtualPlaying = false;
    document.getElementById('duel-play').textContent = '▶ Sync Play All';
  }

  function renderExecStrip(vObj) {
    const winnerEl = document.getElementById('exec-winner');
    if (VIDEOS.length > 1) {
      const ranked = VIDEOS.map((v, i) => ({ i, v, p: safeNum(v.diagnosis && v.diagnosis.win_prob_vs_niche_flop_median, 0) })).sort((a, b) => b.p - a.p);
      const w = ranked[0], runner = ranked[1];
      const edge = ((w.p - runner.p) * 100).toFixed(1);
      const label = Math.abs(w.p - runner.p) < 0.005
        ? `⚖ TIE: ${esc(w.v.video_metadata.filename)} vs ${esc(runner.v.video_metadata.filename)}`
        : `🏆 WINNER: ${esc(w.v.video_metadata.filename)} (+${edge}% vs ${esc(runner.v.video_metadata.filename)})`;
      winnerEl.innerHTML = `<span class="winner-badge">${label}</span>`;
    } else {
      winnerEl.innerHTML = `<span class="winner-badge">🎬 ${esc(vObj.video_metadata.filename)}</span>`;
    }
    const hw = vObj.hardware_profile || {};
    document.getElementById('exec-submeta').textContent =
      `Schema ${vObj.schema_version || 'v2.2'} · ${getClipDur(vObj)}s · ${hw.tier || 'CPU'} · Saliency: ${(vObj.model_manifest?.saliency?.backend || 'UNISAL')}`;

    const diag = vObj.diagnosis || {};
    document.getElementById('exec-prob').textContent = (safeNum(diag.win_prob_vs_niche_flop_median, 0) * 100).toFixed(0) + '%';

    const gate = diag.trust_gate || (CAL ? CAL.trust_gate : 'UNCALIBRATED_HEURISTIC_MODE');
    const pill = document.getElementById('exec-cred-pill');
    const sub = document.getElementById('exec-cred-sub');
    const pText = (CAL && CAL.permutation_p_value != null) ? String(CAL.permutation_p_value) : '—';
    if (gate === 'VERIFIED_NICHE_SIGNAL' && CAL) {
      pill.className = 'cred-pill cred-ok';
      pill.textContent = `VERIFIED · LOOCV ${(safeNum(CAL.loco_pairwise_accuracy) * 100).toFixed(1)}%`;
      sub.textContent = `${CAL.n_pairs} pairs · ${CAL.n_creators} creators · p=${pText}`;
    } else if (gate === 'SELF_CALIBRATED_SINGLE_CREATOR' && CAL) {
      pill.className = 'cred-pill cred-ok';
      pill.textContent = `SELF-CAL · CV ${(safeNum(CAL.loco_pairwise_accuracy) * 100).toFixed(1)}%`;
      sub.textContent = `${CAL.n_pairs} personal pairs · p=${pText} (1 creator)`;
    } else if ((gate === 'EMERGING_SIGNAL_COLLECT_MORE_PAIRS' || gate === 'EMERGING_SELF_SIGNAL_COLLECT_MORE_PAIRS') && CAL) {
      pill.className = 'cred-pill cred-warn';
      pill.textContent = `EMERGING · CV ${(safeNum(CAL.loco_pairwise_accuracy) * 100).toFixed(1)}%`;
      sub.textContent = `${CAL.n_pairs} pairs · p=${pText} — add more pairs`;
    } else if (gate === 'NOISE_WARNING_DO_NOT_TRUST_WEIGHTS') {
      pill.className = 'cred-pill cred-bad';
      pill.textContent = '⚠ NOISE WARNING';
      sub.textContent = CAL ? `CV ${(safeNum(CAL.loco_pairwise_accuracy) * 100).toFixed(1)}% · p=${pText}` : 'Signal failed permutation test';
    } else {
      pill.className = 'cred-pill cred-warn';
      pill.textContent = '⚠ UNCALIBRATED HEURISTIC';
      sub.textContent = 'Run CALIBRATE_NICHE_PAIRS for proof';
    }

    const fixList = document.getElementById('exec-fixes');
    const fixes = vObj.timestamped_fixes || [];
    if (fixes.length) {
      fixList.innerHTML = fixes.map(fx => {
        const ts = safeNum(fx.t_sec, 0);
        const sev = safeSev(fx.severity);
        return `<button class="fix-pill" data-seek="${ts}"><span class="fix-ts mono">[${fmtTime(ts)}]</span><span class="fix-sev-${sev}">${sev}</span><span>${esc(fx.command)}</span></button>`;
      }).join('');
      fixList.querySelectorAll('[data-seek]').forEach(btn => {
        btn.addEventListener('click', () => { switchTab('autopsy'); seekMain(parseFloat(btn.dataset.seek)); });
      });
    } else {
      const note = diag.frontier_status_note || 'No major structural flags detected.';
      fixList.innerHTML = `<div class="submeta" style="color:#6EE7B7">✓ ${esc(note)}</div>`;
    }
  }

  function renderVariantPills() {
    const box = document.getElementById('variant-pills');
    box.innerHTML = VIDEOS.map((v, i) =>
      `<button type="button" class="m3-chip m3-chip--filter m3-state-layer ${i === activeIdx ? 'is-selected' : ''}" data-m3-ripple aria-pressed="${i === activeIdx ? 'true' : 'false'}" data-v="${i}" title="${esc(v.video_metadata.filename)}"><span class="m3-chip__label">${variantLabel(i)}: ${esc(v.video_metadata.filename)}</span></button>`
    ).join('');
    box.querySelectorAll('[data-v]').forEach(btn => btn.addEventListener('click', () => loadVariant(parseInt(btn.dataset.v, 10))));
    if (window.M3X && typeof window.M3X.init === 'function') {
      try { window.M3X.init(box); } catch (_e) {}
    }
  }

  function renderMiniKPIs(vObj) {
    const k = vObj.summary_kpis || {};
    const debt = (vObj.cognitive && vObj.cognitive.curiosity_debt) || {};
    const items = [
      ['0–3s Clarity', safeNum(k.hook_3s_clarity_mean).toFixed(0)],
      ['Signal/Spam', safeNum(k.hook_3s_signal_to_spam_mean).toFixed(2)],
      ['UI Coll %', safeNum(k.overall_ui_hard_collision_mean_pct).toFixed(1) + '%'],
      ['Loop Score', safeNum(debt.recontextualization_loop_score).toFixed(0)],
      ['Exit Ramps', ((debt.zero_exit_ramp_violations || []).length) + 's'],
      ['DM Tail', (safeNum(vObj.cognitive?.persona_council?.tail_dm_send_rate) * 100).toFixed(0) + '%'],
    ];
    document.getElementById('mini-kpis').innerHTML = items.map(([lbl, val]) =>
      `<div class="kpi-mini"><div class="k">${esc(lbl)}</div><div class="v mono">${esc(val)}</div></div>`
    ).join('');
  }

  function renderKaraokeStrip(vObj) {
    const box = document.getElementById('karaoke-strip');
    const rawWords = (vObj.events && vObj.events.transcript_words) || [];
    if (rawWords.length) {
      karaokeWords = rawWords.map(w => ({
        word: String(w.word || ''),
        start: safeNum(w.start, 0),
        end: safeNum(w.end, safeNum(w.start, 0) + 0.3),
        bits: w.surprisal_bits != null ? safeNum(w.surprisal_bits, null) : null,
      }));
    } else {
      const sps = (vObj.cognitive && vObj.cognitive.surprisal_per_sec) || [];
      karaokeWords = (vObj.timeline || []).filter(r => r.transcript_window_3s).map(r => ({
        word: String(r.transcript_window_3s),
        start: safeNum(r.t_sec, 0),
        end: safeNum(r.t_sec, 0) + 1.0,
        bits: sps[r.t_sec] != null ? safeNum(sps[r.t_sec], null) : null,
      }));
    }
    lastKaraokeIdx = -1;
    if (!karaokeWords.length) {
      box.innerHTML = '<span style="color:var(--dim);font-size:11px">No spoken transcript detected (visual-only clip).</span>';
      return;
    }
    box.innerHTML = karaokeWords.map((w, i) => {
      const cls = (w.bits != null && w.bits >= 9.0) ? 'kw-hi' : ((w.bits != null && w.bits < 5.5) ? 'kw-lo' : 'kw-mid');
      const tip = w.bits != null ? `${w.bits.toFixed(1)} bits @ ${fmtTime(w.start)}` : fmtTime(w.start);
      return `<span class="kw ${cls}" data-kidx="${i}" data-t="${w.start}" title="${esc(tip)}">${esc(w.word)}</span>`;
    }).join(' ');
  }
  document.getElementById('karaoke-strip').addEventListener('click', e => {
    const sp = e.target.closest('.kw');
    if (sp) seekMain(safeNum(sp.dataset.t, 0));
  });

  function updateKaraokeHighlight(tSec) {
    if (!karaokeWords.length) return;
    let found = -1;
    for (let i = 0; i < karaokeWords.length; i++) {
      if (tSec >= karaokeWords[i].start && tSec <= karaokeWords[i].end + 0.15) { found = i; break; }
    }
    if (found === lastKaraokeIdx) return;
    const box = document.getElementById('karaoke-strip');
    if (lastKaraokeIdx >= 0) {
      const oldEl = box.querySelector(`[data-kidx="${lastKaraokeIdx}"]`);
      if (oldEl) oldEl.classList.remove('active');
    }
    lastKaraokeIdx = found;
    if (found >= 0) {
      const el = box.querySelector(`[data-kidx="${found}"]`);
      if (el) {
        el.classList.add('active');
        // Container-only scroll (never jumps outer window!)
        box.scrollTop = Math.max(0, el.offsetTop - box.clientHeight / 2 + el.offsetHeight / 2);
      }
    }
  }

  function renderHookRewrites(vObj) {
    const card = document.getElementById('hook-rewrites-card');
    const obj = vObj.hook_rewrites || (vObj.cognitive && vObj.cognitive.hook_rewrites) || null;
    const list = (obj && Array.isArray(obj.rewrites)) ? obj.rewrites : (Array.isArray(obj) ? obj : []);
    currentRewriteTexts = [];
    if (!list.length) { card.style.display = 'none'; return; }
    card.style.display = 'block';
    const origBits = (obj && obj.original_hook_bits != null) ? safeNum(obj.original_hook_bits) : null;
    document.getElementById('rw-meta').textContent = origBits != null
      ? `Original hook: ${origBits.toFixed(1)}b · Scorer: ${(obj && obj.surprisal_scorer) || 'LM'}`
      : '3 Targeted Archetypes';

    document.getElementById('hook-rewrites-list').innerHTML = list.map((rw, idx) => {
      const script = String(rw.spoken_hook_0_3s || rw.hook_text || rw.rewrite || rw.hook || rw.text || '');
      currentRewriteTexts.push(script);
      const arch = String(rw.archetype || rw.angle || rw.strategy || 'rewrite').replace(/_/g, ' ');
      const bits = rw.rewrite_hook_bits != null ? safeNum(rw.rewrite_hook_bits, null) : (rw.surprisal_bits != null ? safeNum(rw.surprisal_bits, null) : null);
      const delta = rw.delta_surprisal_bits != null ? safeNum(rw.delta_surprisal_bits, null) : (bits != null && origBits != null ? bits - origBits : null);
      const badge = delta != null ? `${delta >= 0 ? '+' : ''}${delta.toFixed(1)}b` : (bits != null ? `${bits.toFixed(1)}b` : '✓');
      const vis = rw.frame0_visual_direction || '';
      const ost = rw.on_screen_text_3w || '';
      const why = rw.why_it_beats_original || rw.rationale || '';
      return `<div class="rw-card">
        <div class="rw-head"><span class="rw-arch">${esc(arch)}</span><span class="rw-delta mono">${esc(badge)}</span></div>
        <div class="rw-script">“${esc(script)}”</div>
        ${vis ? `<div class="submeta" style="margin:0"><strong>Frame 0:</strong> ${esc(vis)}</div>` : ''}
        ${ost ? `<div class="submeta" style="margin:0"><strong>Text overlay:</strong> <span class="mono">${esc(ost)}</span></div>` : ''}
        ${why ? `<div class="submeta" style="margin:0;color:var(--dim)">${esc(why)}</div>` : ''}
        <div style="margin-top:auto;padding-top:4px"><button type="button" class="m3-button m3-button--tonal m3-button--xs" data-copy-rw="${idx}"><span class="m3-button__label">Copy Hook</span></button></div>
      </div>`;
    }).join('');
    document.querySelectorAll('[data-copy-rw]').forEach(btn => {
      btn.addEventListener('click', () => copyText(currentRewriteTexts[parseInt(btn.dataset.copyRw, 10)] || '', btn));
    });
  }

  function renderLoopsTable(vObj) {
    const debt = (vObj.cognitive && vObj.cognitive.curiosity_debt) || {};
    const loops = debt.open_loops || [];
    document.getElementById('loop-summary').textContent =
      `Handoff: ${(safeNum(debt.staggered_handoff_score) * 100).toFixed(0)}% · PCR: ${safeNum(debt.payoff_compression_ratio).toFixed(2)} · Loop: ${safeNum(debt.recontextualization_loop_score).toFixed(0)}/100`;
    document.getElementById('loops-tbody').innerHTML = loops.length ? loops.map(lp => {
      const op = safeNum(lp.opened_at_s, 0);
      const cl = lp.closed_at_s == null ? null : safeNum(lp.closed_at_s, 0);
      const dots = '●'.repeat(Math.max(0, Math.min(5, Math.round(safeNum(lp.stakes_1_to_5, 0)))));
      return `<tr>
        <td class="mono">${esc(lp.id)}</td>
        <td>${esc(lp.loop_type)}</td>
        <td class="mono"><button class="ts-chip" data-seek="${op}">${fmtTime(op)}</button></td>
        <td class="mono">${cl == null ? '<span style="color:var(--emerald)">OPEN</span>' : `<button class="ts-chip" data-seek="${cl}">${fmtTime(cl)}</button>`}</td>
        <td class="mono">${dots}</td>
        <td>${esc(lp.question_summary || '')}</td>
      </tr>`;
    }).join('') : '<tr><td colspan="6" style="color:var(--dim)">No open loops extracted.</td></tr>';
    document.querySelectorAll('#loops-tbody [data-seek]').forEach(btn => btn.addEventListener('click', () => seekMain(parseFloat(btn.dataset.seek))));
  }

  // Dual-Layer HiDPI Canvas Tracks
  const trackBoxes = Array.from(document.querySelectorAll('.track-canvas-box'));
  function resizeTrackCanvases() {
    const dpr = window.devicePixelRatio || 1;
    trackBoxes.forEach(box => {
      const r = box.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return;
      box.querySelectorAll('canvas').forEach(c => {
        c.width = Math.round(r.width * dpr);
        c.height = Math.round(r.height * dpr);
      });
    });
  }

  function drawAllStaticTracks() {
    resizeTrackCanvases();
    const vObj = VIDEOS[activeIdx];
    const tl = vObj.timeline || [];
    if (!tl.length) return;
    const dur = getClipDur(vObj);
    const [t0, t1] = getTimeBounds(vObj);
    const span = Math.max(0.5, t1 - t0);
    const debtObj = (vObj.cognitive && vObj.cognitive.curiosity_debt) || {};
    const debtArr = debtObj.curiosity_debt || [];
    const exitSet = new Set(debtObj.zero_exit_ramp_violations || []);

    trackBoxes.forEach(box => {
      const tid = parseInt(box.dataset.track, 10);
      const c = box.querySelector('.data-c');
      const dpr = window.devicePixelRatio || 1;
      const W = c.width, H = c.height;
      if (W <= 0 || H <= 0) return;
      const ctx = c.getContext('2d');
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, W, H);
      ctx.scale(dpr, dpr);
      const w = W / dpr, h = H / dpr;
      const padT = 8, padB = 18, plotH = h - padT - padB;
      const xOf = t => ((t - t0) / span) * w;

      ctx.strokeStyle = 'rgba(148,163,184,0.12)'; ctx.lineWidth = 1;
      for (let g = 0; g <= 2; g++) {
        const y = padT + (plotH * g / 2);
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      }

      ctx.save();
      ctx.beginPath(); ctx.rect(0, padT, w, plotH); ctx.clip();

      if (tid === 0) {
        tl.forEach(r => {
          if (r.t_sec + 1 < t0 || r.t_sec > t1) return;
          if (safeNum(r.pixel_chaos) >= 0.45 && safeNum(r.signal_to_spam_ratio, 9) < 0.9) {
            ctx.fillStyle = 'rgba(239,68,68,0.22)';
            ctx.fillRect(xOf(r.t_sec), padT, Math.max(2, w / span), plotH);
          }
        });
        const maxS = Math.max(1.0, ...tl.map(r => Math.max(safeNum(r.semantic_surprise), safeNum(r.pixel_chaos))));
        drawLine(ctx, tl, dur, xOf, r => padT + plotH * (1 - safeNum(r.pixel_chaos) / maxS), '#94A3B8', 1.6, false, '', padT + plotH);
        drawLine(ctx, tl, dur, xOf, r => padT + plotH * (1 - safeNum(r.semantic_surprise) / maxS), '#10B981', 2.2, true, 'rgba(16,185,129,0.16)', padT + plotH);
      } else if (tid === 1) {
        tl.forEach(r => {
          if (r.t_sec + 1 < t0 || r.t_sec > t1) return;
          if (safeNum(r.total_reading_load_wpm) > 180) {
            ctx.fillStyle = 'rgba(245,158,11,0.17)';
            ctx.fillRect(xOf(r.t_sec), padT, Math.max(2, w / span), plotH);
          }
          const pct = Math.min(100, safeNum(r.ui_hard_collision_pct));
          const bh = (pct / 100) * plotH;
          ctx.fillStyle = 'rgba(239,68,68,0.45)';
          ctx.fillRect(xOf(r.t_sec) + 1, padT + plotH - bh, Math.max(2, (w / span) - 2), bh);
        });
        drawLine(ctx, tl, dur, xOf, r => padT + plotH * (1 - Math.min(100, safeNum(r.clarity_score)) / 100), '#06B6D4', 2.2, false, '', padT + plotH);
      } else if (tid === 2) {
        const maxD = Math.max(5, ...debtArr);
        for (let t = Math.floor(t0); t <= Math.ceil(t1); t++) {
          if (exitSet.has(t)) {
            ctx.fillStyle = 'rgba(239,68,68,0.28)';
            ctx.fillRect(xOf(t), padT, Math.max(2, w / span), plotH);
          }
        }
        ctx.beginPath(); let started = false;
        for (let t = 0; t < debtArr.length; t++) {
          const xL = xOf(t), xR = xOf(t + 1), y = padT + plotH * (1 - safeNum(debtArr[t]) / maxD);
          if (!started) { ctx.moveTo(xL, y); started = true; } else { ctx.lineTo(xL, y); }
          ctx.lineTo(xR, y);
        }
        ctx.strokeStyle = '#8B5CF6'; ctx.lineWidth = 2.4; ctx.stroke();
        (debtObj.open_loops || []).forEach(lp => {
          const op = safeNum(lp.opened_at_s);
          if (op >= t0 && op <= t1) {
            const lx = xOf(op);
            ctx.fillStyle = '#10B981'; ctx.fillRect(lx - 1, padT, 2, 12);
            ctx.font = 'bold 9px ui-monospace,monospace';
            ctx.fillText('+' + String(lp.id), Math.min(w - 26, lx + 3), padT + 10);
          }
          if (lp.closed_at_s != null) {
            const cl = safeNum(lp.closed_at_s);
            if (cl >= t0 && cl <= t1) {
              ctx.fillStyle = '#F59E0B'; ctx.fillRect(xOf(cl) - 1, padT, 2, 12);
            }
          }
        });
      } else if (tid === 3) {
        // Full-height crimson dead-air danger band (fixes 0px invisible bars!)
        tl.forEach(r => {
          if (r.t_sec + 1 < t0 || r.t_sec > t1) return;
          if (r.is_dead_air) {
            ctx.fillStyle = 'rgba(239,68,68,0.22)';
            ctx.fillRect(xOf(r.t_sec), padT, Math.max(2, w / span), plotH);
          }
          const norm = Math.max(0, Math.min(1, (safeNum(r.audio_rms_db, -55) + 55) / 50));
          const bh = norm * plotH;
          if (bh > 0.5) {
            ctx.fillStyle = 'rgba(100,116,139,0.32)';
            ctx.fillRect(xOf(r.t_sec) + 1, padT + plotH - bh, Math.max(2, (w / span) - 2), bh);
          }
        });
        // Tension curve + isolated single-second dot rendering
        ctx.strokeStyle = '#8B5CF6'; ctx.fillStyle = '#8B5CF6'; ctx.lineWidth = 2.2;
        ctx.beginPath(); let runLen = 0; let lastPt = null;
        tl.forEach(r => {
          if (r.visual_verbal_tension == null) {
            if (runLen === 1 && lastPt) { ctx.stroke(); ctx.beginPath(); ctx.arc(lastPt[0], lastPt[1], 2.5, 0, Math.PI * 2); ctx.fill(); ctx.beginPath(); }
            runLen = 0; lastPt = null; return;
          }
          const x = xOf(r.t_sec + 0.5), y = padT + plotH * (1 - safeNum(r.visual_verbal_tension));
          if (runLen === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          runLen++; lastPt = [x, y];
        });
        ctx.stroke();
        if (runLen === 1 && lastPt) { ctx.beginPath(); ctx.arc(lastPt[0], lastPt[1], 2.5, 0, Math.PI * 2); ctx.fill(); }
        (vObj.events?.cut_timestamps || []).forEach(ct => {
          if (ct < t0 || ct > t1) return;
          ctx.fillStyle = '#F59E0B'; ctx.fillRect(xOf(ct) - 1, padT, 2, 11);
        });
      }
      ctx.restore();

      ctx.fillStyle = '#64748B'; ctx.font = '10px ui-monospace,monospace';
      for (let i = 0; i <= 6; i++) {
        const ts = t0 + (span * i / 6);
        const x = Math.min(w - 28, Math.max(2, xOf(ts) - 10));
        ctx.fillText(fmtTime(ts), x, h - 4);
      }
    });
  }

  function drawLine(ctx, tl, dur, xOf, yOf, color, lw, fill, fillColor, baseY) {
    if (!tl.length) return;
    const pts = tl.map(r => [xOf(r.t_sec + 0.5), yOf(r)]);
    // Extend cleanly to [0, dur] so Hook Zoom leaves zero left/right gaps
    pts.unshift([xOf(0), pts[0][1]]);
    pts.push([xOf(dur), pts[pts.length - 1][1]]);
    ctx.beginPath();
    pts.forEach(([x, y], idx) => idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y));
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.stroke();
    if (fill) {
      ctx.lineTo(pts[pts.length - 1][0], baseY); ctx.lineTo(pts[0][0], baseY); ctx.closePath();
      ctx.fillStyle = fillColor; ctx.fill();
    }
  }

  function drawPlayheads(tSec) {
    const [t0, t1] = getTimeBounds(VIDEOS[activeIdx]);
    const frac = (tSec - t0) / Math.max(0.5, t1 - t0);
    trackBoxes.forEach(box => {
      const c = box.querySelector('.play-c');
      const dpr = window.devicePixelRatio || 1;
      const ctx = c.getContext('2d');
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, c.width, c.height);
      if (frac < 0 || frac > 1) return;
      ctx.fillStyle = '#06B6D4';
      ctx.fillRect(frac * c.width - dpr, 0, 2 * dpr, c.height);
    });
  }

  const tooltip = document.getElementById('tooltip');
  function seekFromPointer(e, box) {
    const r = box.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width)));
    const [t0, t1] = getTimeBounds(VIDEOS[activeIdx]);
    return t0 + frac * (t1 - t0);
  }
  trackBoxes.forEach(box => {
    box.addEventListener('pointerdown', e => {
      e.preventDefault();
      draggingTrack = true;
      try { box.setPointerCapture(e.pointerId); } catch (_err) {}
      seekMain(seekFromPointer(e, box));
    });
    box.addEventListener('pointermove', e => {
      const t = seekFromPointer(e, box);
      if (draggingTrack) seekMain(t);
      const vObj = VIDEOS[activeIdx];
      const row = getRowAt(vObj, t);
      const dArr = (vObj.cognitive?.curiosity_debt?.curiosity_debt) || [];
      const debt = dArr[Math.min(Math.max(0, dArr.length - 1), Math.floor(t))] ?? 0;
      tooltip.style.display = 'block';
      tooltip.style.left = Math.max(8, Math.min(window.innerWidth - 292, e.clientX + 14)) + 'px';
      tooltip.style.top = Math.max(8, Math.min(window.innerHeight - 115, e.clientY - 12)) + 'px';
      tooltip.innerHTML = `<div style="color:#67E8F9;font-weight:700">t = ${fmtTime(t)}</div>`
        + `JEPA Surp: ${safeNum(row.semantic_surprise).toFixed(2)} · Chaos: ${safeNum(row.pixel_chaos).toFixed(2)}<br>`
        + `Clarity: ${safeNum(row.clarity_score).toFixed(0)} · UI Coll: ${safeNum(row.ui_hard_collision_pct).toFixed(1)}%<br>`
        + `Curiosity Debt: ${debt} · Load: ${safeNum(row.total_reading_load_wpm).toFixed(0)} WPM<br>`
        + `Tension: ${row.visual_verbal_tension == null ? '—' : safeNum(row.visual_verbal_tension).toFixed(2)} · RMS: ${safeNum(row.audio_rms_db).toFixed(1)} dB`;
    });
    box.addEventListener('pointerup', e => {
      draggingTrack = false;
      try { box.releasePointerCapture(e.pointerId); } catch (_err) {}
    });
    box.addEventListener('pointerleave', () => { if (!draggingTrack) tooltip.style.display = 'none'; });
  });
  window.addEventListener('pointerup', () => { draggingTrack = false; });

  function getCurrentMainTime() {
    return mainHasMp4 ? (mainVideo.currentTime || 0) : virtualTime;
  }
  function updateMainVisuals(tSec) {
    const vObj = VIDEOS[activeIdx];
    const dur = getClipDur(vObj);
    document.getElementById('time-readout').textContent = `${fmtTime(tSec)} / ${fmtTime(dur)}`;
    if (!mainHasMp4) renderProceduralFrame(mainBg, vObj, tSec);
    renderHeatmap(tSec, salCache.get(activeIdx) || null, mainHeat);
    drawPlayheads(tSec);
    updateKaraokeHighlight(tSec);
    const collPct = safeNum(getRowAt(vObj, tSec).ui_hard_collision_pct, 0);
    if (collPct >= 20) {
      uiCollPill.style.display = 'block';
      uiCollPill.textContent = `⚠ UI COLLISION ${collPct.toFixed(0)}%`;
    } else {
      uiCollPill.style.display = 'none';
    }
  }
  function seekMain(tSec) {
    const vObj = VIDEOS[activeIdx];
    const actualDur = (mainHasMp4 && Number.isFinite(mainVideo.duration) && mainVideo.duration > 0)
      ? mainVideo.duration : getClipDur(vObj);
    const clamped = Math.max(0, Math.min(Math.max(0.05, actualDur - 0.05), tSec));
    // Auto-unzoom if seeking past 5s so playhead never disappears off-screen!
    if (hookZoom && clamped > 5.0) {
      hookZoom = false;
      document.getElementById('btn-hook-zoom').classList.remove('active');
      document.getElementById('btn-full-zoom').classList.add('active');
      drawAllStaticTracks();
    }
    if (mainHasMp4) {
      if (mainVideo.readyState >= 1) mainVideo.currentTime = clamped;
      else mainVideo.addEventListener('loadedmetadata', () => { mainVideo.currentTime = clamped; }, { once: true });
    } else {
      virtualTime = clamped;
    }
    updateMainVisuals(clamped);
  }

  function refreshDuelHeatmaps(force = false) {
    const t = duelPlayers.length && duelPlayers[duelMasterIdx]?.hasMp4
      ? duelPlayers[duelMasterIdx].video.currentTime
      : duelVirtualTime;
    duelPlayers.forEach((p, idx) => {
      renderSafeZoneHUD(p.hud, hudPlatform);
      renderHeatmap(Math.min(t, Math.max(0, p.dur - 0.05)), salCache.get(idx) || null, p.heat, force);
    });
  }

  function tickLoop(nowMs) {
    const dt = lastWallMs ? Math.min(0.1, (nowMs - lastWallMs) / 1000) : 0;
    lastWallMs = nowMs;

    if (activeTab === 'autopsy' && !draggingTrack) {
      const dur = getClipDur(VIDEOS[activeIdx]);
      if (mainHasMp4) {
        if (!mainVideo.paused && !mainVideo.ended) {
          if (hookLoop && mainVideo.currentTime >= Math.min(5.0, dur - 0.05)) mainVideo.currentTime = 0;
          updateMainVisuals(mainVideo.currentTime);
        }
      } else if (virtualPlaying) {
        virtualTime += dt * virtualSpeed;
        if (hookLoop && virtualTime >= Math.min(5.0, dur - 0.05)) virtualTime = 0;
        if (virtualTime >= dur) virtualTime = 0;
        updateMainVisuals(virtualTime);
      }
    }

    if (activeTab === 'duel' && duelPlayers.length) {
      const m = duelPlayers[duelMasterIdx] || duelPlayers[0];
      const maxD = Math.max(...duelPlayers.map(p => p.dur), 1);
      if (m.hasMp4 && !m.video.paused) {
        const t = m.video.currentTime;
        if (duelHookLoop && t >= Math.min(5.0, maxD - 0.05)) m.video.currentTime = 0;
        duelPlayers.forEach((p, idx) => {
          const targetT = Math.min(t, Math.max(0, p.dur - 0.05));
          if (p.hasMp4 && idx !== duelMasterIdx) {
            if (t >= p.dur - 0.05) {
              if (!p.video.paused) p.video.pause();
            } else if (!p.video.seeking && Math.abs(p.video.currentTime - targetT) > 0.12 && (nowMs - (p.lastSyncMs || 0)) > 250) {
              p.video.currentTime = targetT;
              p.lastSyncMs = nowMs;
            }
          } else if (!p.hasMp4) {
            renderProceduralFrame(p.bg, VIDEOS[idx], targetT);
          }
          renderHeatmap(targetT, salCache.get(idx) || null, p.heat);
        });
        document.getElementById('duel-clock').textContent = fmtTime(t);
      } else if (!m.hasMp4 && duelVirtualPlaying) {
        duelVirtualTime += dt * duelSpeed;
        if (duelHookLoop && duelVirtualTime >= Math.min(5.0, maxD - 0.05)) duelVirtualTime = 0;
        if (duelVirtualTime >= maxD) duelVirtualTime = 0;
        duelPlayers.forEach((p, idx) => {
          const pt = Math.min(duelVirtualTime, Math.max(0, p.dur - 0.05));
          renderProceduralFrame(p.bg, VIDEOS[idx], pt);
          renderHeatmap(pt, salCache.get(idx) || null, p.heat);
        });
        document.getElementById('duel-clock').textContent = fmtTime(duelVirtualTime);
      }
    }
    requestAnimationFrame(tickLoop);
  }

  // Council Tab + HiDPI Arousal Histogram
  function drawArousalHist(vObj) {
    const hc = document.getElementById('arousal-hist');
    const r = hc.getBoundingClientRect();
    if (r.width <= 0) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.round(r.width), h = 200;
    hc.width = Math.round(w * dpr); hc.height = Math.round(h * dpr);
    const ctx = hc.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const personas = (vObj.cognitive?.persona_council?.personas) || [];
    const counts = [0, 0, 0, 0, 0];
    personas.forEach(p => {
      const idx = Math.max(0, Math.min(4, Math.round(safeNum(p.arousal, 0)) + 2));
      counts[idx]++;
    });
    const maxC = Math.max(1, ...counts);
    const labels = ['-2 Rage', '-1 Bored', '0 Neutral', '+1 Mild', '+2 Share!'];
    const colors = ['#EF4444', '#F59E0B', '#64748B', '#06B6D4', '#10B981'];
    const padX = 24, gap = Math.max(10, Math.round(w * 0.035));
    const bw = Math.max(24, (w - padX * 2 - gap * 4) / 5);
    counts.forEach((cnt, i) => {
      const x = padX + i * (bw + gap);
      const bh = (cnt / maxC) * (h - 58);
      ctx.fillStyle = colors[i];
      ctx.fillRect(x, h - 30 - bh, bw, bh);
      ctx.fillStyle = '#F8FAFC'; ctx.font = 'bold 14px ui-monospace,monospace'; ctx.textAlign = 'center';
      ctx.fillText(String(cnt), x + bw / 2, h - 36 - bh);
      ctx.fillStyle = '#94A3B8'; ctx.font = '11px sans-serif';
      ctx.fillText(labels[i], x + bw / 2, h - 10);
    });
    ctx.textAlign = 'left';
  }

  function renderCouncil(vObj) {
    const c = vObj.cognitive?.persona_council || {};
    const personas = c.personas || [];
    const pol = c.polarization_variance || {};
    const badge = document.getElementById('bimodal-badge');
    if (pol.is_bimodal_r0_signal) {
      badge.className = 'cred-pill cred-ok';
      badge.textContent = `🔥 BIMODAL R0 SIGNAL · BC=${safeNum(pol.sarle_bimodality_bc).toFixed(2)}`;
    } else {
      badge.className = 'cred-pill cred-warn';
      badge.textContent = `FLAT / UNIMODAL · BC=${safeNum(pol.sarle_bimodality_bc).toFixed(2)}`;
    }
    drawArousalHist(vObj);

    document.getElementById('council-kpis').innerHTML = [
      ['Tail DM Rate', (safeNum(c.tail_dm_send_rate) * 100).toFixed(0) + '%'],
      ['p25 Drop Cliff', fmtTime(c.p25_early_drop_s)],
      ['Comment Bait', safeNum(c.comment_loop_bait_score).toFixed(0) + '/100'],
    ].map(([k, v]) => `<div class="kpi-mini"><div class="k">${esc(k)}</div><div class="v mono">${esc(v)}</div></div>`).join('');

    const dms = personas.filter(p => p.would_dm_send === 1 && p.dm_message);
    document.getElementById('dm-cards').innerHTML = dms.length ? dms.map(p => `
      <div class="dm-card">
        <div class="submeta" style="margin:0">${esc(p.persona_id)} → <strong>${esc(p.dm_recipient || 'friend')}</strong></div>
        <div class="dm-msg">“${esc(p.dm_message)}”</div>
        <div class="submeta" style="margin:0">Survived ${fmtTime(p.survival_s)} · Arousal ${safeNum(p.arousal) >= 0 ? '+' : ''}${safeNum(p.arousal)}</div>
      </div>`).join('') : '<div class="submeta">0 of 12 personas passed the anti-sycophancy 3–7 word DM gate. Sharpen specificity or stakes.</div>';

    const swipes = personas.filter(p => p.swipe_timestamp_s != null).sort((a, b) => safeNum(a.swipe_timestamp_s) - safeNum(b.swipe_timestamp_s));
    document.getElementById('swipe-feed').innerHTML = swipes.length ? swipes.map(p => {
      const sts = safeNum(p.swipe_timestamp_s);
      return `<div class="swipe-row">
        <button class="ts-chip mono" data-seek="${sts}">${fmtTime(sts)}</button>
        <div><strong>${esc(p.persona_id)}:</strong> <span style="color:var(--muted)">${esc(p.swipe_reason || 'Swiped away.')}</span></div>
      </div>`;
    }).join('') : '<div class="submeta">All simulated personas watched to completion (or silent clip skipped).</div>';
    document.querySelectorAll('#swipe-feed [data-seek]').forEach(btn => btn.addEventListener('click', () => {
      switchTab('autopsy'); seekMain(parseFloat(btn.dataset.seek));
    }));

    const debates = personas.filter(p => p.comment_trigger_quote);
    document.getElementById('debate-feed').innerHTML = debates.length ? debates.map(p => `
      <div class="swipe-row" style="flex-direction:column;gap:2px">
        <div><strong>${esc(p.persona_id)}</strong> <span style="color:var(--amber)">“${esc(p.comment_trigger_quote)}”</span></div>
        <div class="submeta" style="margin:0">Draft reply: ${esc(p.comment_draft || '')}</div>
      </div>`).join('') : '<div class="submeta">No polarizing comment-debate triggers verified against transcript.</div>';
  }

  // A/B/C Duel Tab (with 1-video benchmark table + longest-MP4 sync!)
  function buildDuelTab() {
    const stages = document.getElementById('duel-stages');
    const soloBox = document.getElementById('duel-audio-solo');
    const singleBanner = document.getElementById('duel-single-banner');
    const scores = VIDEOS.map(v => safeNum(v.diagnosis && v.diagnosis.win_prob_vs_niche_flop_median, 0));
    const maxS = Math.max(...scores);
    const winnerIdx = scores.indexOf(maxS);
    const hasTie = scores.filter(s => Math.abs(s - maxS) < 0.005).length > 1;
    singleBanner.style.display = VIDEOS.length === 1 ? 'block' : 'none';

    stages.innerHTML = VIDEOS.map((v, i) => `
      <article class="m3-card m3-card--elevated duel-stage-card ${i === winnerIdx && !hasTie && VIDEOS.length > 1 ? 'winner' : ''}">
        <div class="card-title">
          <span>Variant ${variantLabel(i)}: ${esc(v.video_metadata.filename)}</span>
          <span class="mono" style="color:var(--emerald)">${(scores[i] * 100).toFixed(0)}%</span>
        </div>
        <div class="stage-wrap">
          <video id="duel-v-${i}" playsinline preload="auto"></video>
          <canvas id="duel-bg-${i}" class="proc-bg" width="360" height="640" style="display:none"></canvas>
          <canvas id="duel-h-${i}" class="heat-canvas" width="360" height="640"></canvas>
          <svg id="duel-hud-${i}" class="hud-svg" viewBox="0 0 1080 1920" preserveAspectRatio="none"></svg>
        </div>
      </article>`).join('');

    duelPlayers = [];
    VIDEOS.forEach((v, i) => {
      const vid = document.getElementById(`duel-v-${i}`);
      const bg = document.getElementById(`duel-bg-${i}`);
      const heat = document.getElementById(`duel-h-${i}`);
      const hud = document.getElementById(`duel-hud-${i}`);
      const hasMp4 = mountVideo(vid, v, i, bg, duelSpeed);
      vid.muted = (i !== soloIdx);
      renderSafeZoneHUD(hud, hudPlatform);
      if (!hasMp4) renderProceduralFrame(bg, v, 0);
      duelPlayers.push({ video: vid, bg, heat, hud, hasMp4, dur: getClipDur(v), lastSyncMs: 0 });
      ensureSaliency(i).then(s => renderHeatmap(0, s, heat, true));
    });

    // Pick longest-duration MP4 as sync master
    duelMasterIdx = 0;
    let bestDur = -1;
    duelPlayers.forEach((p, i) => { if (p.hasMp4 && p.dur > bestDur) { bestDur = p.dur; duelMasterIdx = i; } });

    soloBox.innerHTML = '<span style="font-size:11px;color:var(--muted)">Audio Solo:</span>'
      + VIDEOS.map((_, i) => `<button type="button" class="m3-button m3-button--outlined m3-button--xs ${i === soloIdx ? 'active' : ''}" data-solo="${i}">${variantLabel(i)}</button>`).join('')
      + `<button type="button" class="m3-button m3-button--outlined m3-button--xs ${soloIdx === -1 ? 'active' : ''}" data-solo="-1">Mute</button>`;
    soloBox.querySelectorAll('[data-solo]').forEach(btn => btn.addEventListener('click', () => {
      soloIdx = parseInt(btn.dataset.solo, 10);
      duelPlayers.forEach((p, i) => p.video.muted = (i !== soloIdx));
      soloBox.querySelectorAll('[data-solo]').forEach(b => b.classList.toggle('active', parseInt(b.dataset.solo, 10) === soloIdx));
    }));

    const metrics = [
      ['Outlier Win Prob %', v => safeNum(v.diagnosis?.win_prob_vs_niche_flop_median) * 100, true, '%', 70],
      ['0–3s Hook Clarity', v => safeNum(v.summary_kpis?.hook_3s_clarity_mean), true, '', 68],
      ['0–3s Signal/Spam Ratio', v => safeNum(v.summary_kpis?.hook_3s_signal_to_spam_mean), true, '', 2.0],
      ['UI Hard Collision %', v => safeNum(v.summary_kpis?.overall_ui_hard_collision_mean_pct), false, '%', 12],
      ['Exit-Ramp Violations (s)', v => (v.cognitive?.curiosity_debt?.zero_exit_ramp_violations || []).length, false, 's', 0],
      ['Re-Context Loop Score', v => safeNum(v.cognitive?.curiosity_debt?.recontextualization_loop_score), true, '', 60],
      ['Tail DM-Send Rate %', v => safeNum(v.cognitive?.persona_council?.tail_dm_send_rate) * 100, true, '%', 20],
      ['Comment Bait Score', v => safeNum(v.cognitive?.persona_council?.comment_loop_bait_score), true, '', 40],
    ];
    if (VIDEOS.length === 1) {
      document.getElementById('duel-table-title').textContent = 'Variant A vs. Ideal Outlier Targets';
      let th = '<thead><tr><th>Metric</th><th>Variant A</th><th>Target Benchmark</th><th>Status</th></tr></thead>';
      let tb = '<tbody>' + metrics.map(([name, fn, higherBetter, unit, target]) => {
        const val = fn(VIDEOS[0]);
        const pass = higherBetter ? val >= target : val <= target;
        return `<tr><td>${esc(name)}</td><td class="mono">${val.toFixed(1)}${unit}</td><td class="mono">${higherBetter ? '≥' : '≤'} ${target}${unit}</td><td class="${pass ? 'delta-pos' : 'delta-neg'}">${pass ? '✓ PASS' : '✗ GAP'}</td></tr>`;
      }).join('') + '</tbody>';
      document.getElementById('duel-table').innerHTML = th + tb;
    } else {
      document.getElementById('duel-table-title').textContent = 'Side-by-Side Metric Delta Table (vs Variant A)';
      let th = '<thead><tr><th>Metric</th>' + VIDEOS.map((_, i) => `<th>Variant ${variantLabel(i)}</th>`).join('') + '</tr></thead>';
      let tb = '<tbody>' + metrics.map(([name, fn, higherBetter, unit]) => {
        const base = fn(VIDEOS[0]);
        const cols = VIDEOS.map((v, i) => {
          const val = fn(v);
          if (i === 0) return `<td class="mono">${val.toFixed(1)}${unit}</td>`;
          const d = val - base;
          const good = higherBetter ? d > 0.05 : d < -0.05;
          const cls = Math.abs(d) < 0.05 ? '' : (good ? 'delta-pos' : 'delta-neg');
          return `<td class="mono">${val.toFixed(1)}${unit} <span class="${cls}">(${d >= 0 ? '+' : ''}${d.toFixed(1)})</span></td>`;
        }).join('');
        return `<tr><td>${esc(name)}</td>${cols}</tr>`;
      }).join('') + '</tbody>';
      document.getElementById('duel-table').innerHTML = th + tb;
    }
  }

  // Calibration Tab
  function renderCalibrationTab() {
    const box = document.getElementById('cal-container');
    if (!CAL || !CAL.signed_feature_weights) {
      box.innerHTML = `<div class="card">
        <div class="card-title">Niche Ranker Not Yet Calibrated</div>
        <p style="color:var(--muted)">Running in <strong>UNCALIBRATED HEURISTIC MODE</strong>. To unlock mathematically proven niche weights:</p>
        <ol style="color:var(--text);line-height:1.8">
          <li>Create <code class="mono">/MyDrive/NeuroLab/pairs/&lt;creator_id&gt;/pair_01/</code> with <code class="mono">outlier.mp4</code> (&ge;10× median) and <code class="mono">flop.mp4</code> (&le;0.5× median).</li>
          <li>Add 10–20 matched pairs across 4–6 creators in your niche.</li>
          <li>Run Colab with <code class="mono">MODE = "CALIBRATE_NICHE_PAIRS"</code>.</li>
        </ol>
      </div>`;
      return;
    }
    const maxW = Math.max(0.05, ...CAL.signed_feature_weights.map(x => Math.abs(safeNum(x.weight))));
    const bars = CAL.signed_feature_weights.map(x => {
      const wv = safeNum(x.weight);
      const pct = (Math.abs(wv) / maxW) * 48;
      const left = wv >= 0 ? 50 : (50 - pct);
      const color = wv >= 0 ? 'var(--emerald)' : 'var(--crimson)';
      return `<div class="w-bar-row">
        <span class="mono" style="color:var(--muted)">${esc(x.feature)}</span>
        <div class="w-bar-track"><div class="w-bar-mid"></div><div class="w-bar-fill" style="left:${left}%;width:${pct}%;background:${color}"></div></div>
        <span class="mono" style="text-align:right;color:${color}">${wv >= 0 ? '+' : ''}${wv.toFixed(3)}</span>
      </div>`;
    }).join('');

    const adequacy = CAL.n_pairs >= 25 ? 'Production' : (CAL.n_pairs >= 10 ? 'Emerging' : 'Fragile (<10)');
    const pVal = CAL.permutation_p_value;
    const pColor = (pVal != null && pVal < 0.05) ? 'var(--emerald)' : 'var(--amber)';
    box.innerHTML = `<div class="cal-grid">
      <article class="m3-card m3-card--elevated wr-pad">
        <div class="card-title"><span>Learned ΔΦ Bradley-Terry Weights</span><span style="color:var(--muted)">Green = Outlier Driver · Red = Flop Driver</span></div>
        ${bars}
      </article>
      <article class="m3-card m3-card--elevated wr-pad">
        <div class="card-title">Cross-Validation Proof (${esc(CAL.cv_strategy || 'LOOCV')})</div>
        <div class="metric-tiles">
          <div class="metric-tile"><div class="label">CV Pairwise Acc</div><div class="val mono" style="color:var(--emerald)">${(safeNum(CAL.loco_pairwise_accuracy) * 100).toFixed(1)}%</div></div>
          <div class="metric-tile"><div class="label">Symmetric ROC-AUC</div><div class="val mono" style="color:var(--cyan)">${safeNum(CAL.loco_symmetric_roc_auc).toFixed(3)}</div></div>
          <div class="metric-tile"><div class="label">Permutation p-value</div><div class="val mono" style="color:${pColor}">${pVal != null ? esc(pVal) : '—'}</div></div>
          <div class="metric-tile"><div class="label">Corpus Adequacy</div><div class="val mono" style="font-size:17px">${esc(adequacy)}</div></div>
          <div class="metric-tile"><div class="label">Matched Pairs (N)</div><div class="val mono">${esc(CAL.n_pairs)}</div></div>
          <div class="metric-tile"><div class="label">Creators (K)</div><div class="val mono">${esc(CAL.n_creators)}</div></div>
        </div>
        <div class="submeta" style="margin-top:12px">Trust Gate: <strong class="mono">${esc(CAL.trust_gate)}</strong> · Log-Loss ${safeNum(CAL.loco_log_loss).toFixed(3)} vs Chance ${safeNum(CAL.naive_chance_log_loss, 0.693).toFixed(3)} · C=${esc(CAL.selected_C)}</div>
        ${CAL.statistical_boundary_note ? `<div class="submeta" style="margin-top:6px;color:var(--amber)">${esc(CAL.statistical_boundary_note)}</div>` : ''}
      </article>
    </div>`;
  }

  // 1-Click Editor Cut-List Markdown Export
  function exportCutListMd() {
    const vObj = VIDEOS[activeIdx];
    const fn = String(vObj.video_metadata.filename || 'video');
    const stem = fn.replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '') || 'video';
    const diag = vObj.diagnosis || {};
    const debt = vObj.cognitive?.curiosity_debt || {};
    const council = vObj.cognitive?.persona_council || {};
    const lines = [
      `# Editor Cut-List — ${fn}`,
      '',
      `- **Outlier Win Prob vs Flop Median:** ${(safeNum(diag.win_prob_vs_niche_flop_median) * 100).toFixed(1)}%`,
      `- **Status:** ${diag.draft_status || 'ANALYZED'} | **Trust Gate:** ${diag.trust_gate || 'UNCALIBRATED'}`,
      `- **0–3s Clarity:** ${safeNum(vObj.summary_kpis?.hook_3s_clarity_mean).toFixed(1)} | **Signal/Spam:** ${safeNum(vObj.summary_kpis?.hook_3s_signal_to_spam_mean).toFixed(2)} | **UI Hard Coll:** ${safeNum(vObj.summary_kpis?.overall_ui_hard_collision_mean_pct).toFixed(1)}%`,
      `- **Universal Safe Zone (1080×1920):** X: 120..888, Y: 300..1248`,
      '',
      '## Top Surgical Timestamped Fixes',
    ];
    (vObj.timestamped_fixes || []).forEach(fx => {
      lines.push(`- \`[${fmtTime(fx.t_sec)}]\` **[${safeSev(fx.severity)}]** ${fx.command}`);
    });
    if (!(vObj.timestamped_fixes || []).length) lines.push('- None flagged.');

    lines.push('', '## Zero-Exit-Ramp Danger Zones (Curiosity Debt = 0)');
    (debt.zero_exit_ramp_intervals || []).forEach(([s, e]) => lines.push(`- \`${s}s–${e}s\`: Inject staggered open loop before prior closure.`));
    if (!(debt.zero_exit_ramp_intervals || []).length) lines.push('- None.');

    const uiHits = (vObj.timeline || []).filter(r => safeNum(r.ui_hard_collision_pct) >= 20).map(r => fmtTime(r.t_sec));
    const deadHits = (vObj.timeline || []).filter(r => r.is_dead_air).map(r => fmtTime(r.t_sec));
    const spamHits = (vObj.timeline || []).filter(r => safeNum(r.pixel_chaos) >= 0.45 && safeNum(r.signal_to_spam_ratio, 9) < 0.9).map(r => fmtTime(r.t_sec));
    lines.push('', '## Frame-Level Friction Flags',
      `- **UI Collisions (>=20%):** ${uiHits.length ? uiHits.join(', ') : 'None'}`,
      `- **Dead Air Seconds:** ${deadHits.length ? deadHits.join(', ') : 'None'}`,
      `- **Sensory Spam Seconds:** ${spamHits.length ? spamHits.join(', ') : 'None'}`,
      '',
      '## 12-Persona Tail Council',
      `- **Tail DM-Send Rate:** ${(safeNum(council.tail_dm_send_rate) * 100).toFixed(0)}% | **p25 Drop Cliff:** ${fmtTime(council.p25_early_drop_s)} | **Comment Bait:** ${safeNum(council.comment_loop_bait_score).toFixed(0)}/100`
    );
    (council.personas || []).filter(p => p.would_dm_send === 1 && p.dm_message).forEach(p => {
      lines.push(`  - DM (${p.persona_id} -> ${p.dm_recipient || 'friend'}): "${p.dm_message}"`);
    });
    const rws = (vObj.hook_rewrites?.rewrites || vObj.cognitive?.hook_rewrites?.rewrites || []);
    if (rws.length) {
      lines.push('', '## AI-Rewritten 0–3s Hooks');
      rws.forEach(r => lines.push(`- **${r.archetype}** (${r.delta_surprisal_bits != null ? (r.delta_surprisal_bits >= 0 ? '+' : '') + r.delta_surprisal_bits + 'b' : ''}): "${r.spoken_hook_0_3s}" — *Frame 0:* ${r.frame0_visual_direction || ''}`));
    }

    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${stem}_cut_list.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1500);
    if (window.M3X && typeof window.M3X.toast === 'function') {
      window.M3X.toast({ message: `Exported ${stem}_cut_list.md` });
    }
  }
  document.getElementById('btn-export-md').addEventListener('click', exportCutListMd);

  const TAB_NAMES = ['autopsy', 'duel', 'council', 'calibration'];
  const tabsRoot = document.getElementById('war-room-tabs');
  function _activateTabVisuals(name) {
    if (name === activeTab) return;
    if (activeTab === 'autopsy') pauseMain();
    if (activeTab === 'duel') pauseDuel();
    activeTab = name;
    document.querySelectorAll('.tab-btn').forEach(b => {
      const on = b.dataset.tab === name;
      b.classList.toggle('active', on);
      b.classList.toggle('is-active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
      b.setAttribute('tabindex', on ? '0' : '-1');
    });
    document.querySelectorAll('.panel').forEach(p => {
      const on = p.id === 'panel-' + name;
      p.classList.toggle('active', on);
      if (on) p.removeAttribute('hidden');
      else p.setAttribute('hidden', '');
    });
    if (name === 'autopsy') { drawAllStaticTracks(); drawPlayheads(getCurrentMainTime()); updateMainVisuals(getCurrentMainTime()); }
    if (name === 'duel') { if (!duelPlayers.length) buildDuelTab(); else refreshDuelHeatmaps(true); }
    if (name === 'council') { drawArousalHist(VIDEOS[activeIdx]); }
  }
  function switchTab(name) {
    const idx = TAB_NAMES.indexOf(name);
    const m3Tabs = (window.M3X && tabsRoot) ? window.M3X.getInstance(tabsRoot, 'tabs') : null;
    if (m3Tabs && idx >= 0 && typeof m3Tabs.select === 'function') {
      m3Tabs.select(idx);
    }
    _activateTabVisuals(name);
  }
  if (tabsRoot) {
    tabsRoot.addEventListener('m3:tabs-change', e => {
      const nm = e.detail && e.detail.tab && e.detail.tab.dataset ? e.detail.tab.dataset.tab : '';
      if (nm) _activateTabVisuals(nm);
    });
  }
  document.querySelectorAll('.tab-btn').forEach(btn => btn.addEventListener('click', () => _activateTabVisuals(btn.dataset.tab)));
  document.addEventListener('m3-theme-controller:change', () => {
    requestAnimationFrame(() => {
      drawAllStaticTracks();
      drawPlayheads(getCurrentMainTime());
      if (activeTab === 'council') drawArousalHist(VIDEOS[activeIdx]);
    });
  });

  async function loadVariant(idx) {
    pauseMain();
    activeIdx = idx;
    const vObj = VIDEOS[idx];
    const dur = getClipDur(vObj);
    document.getElementById('stage-filename').textContent = `Variant ${variantLabel(idx)}: ${vObj.video_metadata.filename}`;
    mainHasMp4 = mountVideo(mainVideo, vObj, idx, mainBg, virtualSpeed);
    virtualTime = 0; virtualPlaying = false;
    syncMainPlayBtn();

    const hzBtn = document.getElementById('btn-hook-zoom');
    if (dur <= 5.0) {
      hzBtn.disabled = true; hzBtn.title = 'Clip is <=5s';
      hookZoom = false; hzBtn.classList.remove('active'); document.getElementById('btn-full-zoom').classList.add('active');
    } else {
      hzBtn.disabled = false; hzBtn.title = '';
    }

    renderExecStrip(vObj);
    renderVariantPills();
    renderMiniKPIs(vObj);
    renderKaraokeStrip(vObj);
    renderHookRewrites(vObj);
    renderLoopsTable(vObj);
    renderCouncil(vObj);
    renderSafeZoneHUD(mainHud, hudPlatform);
    drawAllStaticTracks();
    updateMainVisuals(0);
    await ensureSaliency(idx);
    if (activeIdx !== idx) return; // Guard rapid A->B click race
    renderHeatmap(getCurrentMainTime(), salCache.get(idx) || null, mainHeat, true);
  }

  function togglePlayActive() {
    if (activeTab === 'duel') {
      document.getElementById('duel-play').click();
      return;
    }
    if (mainHasMp4) {
      if (mainVideo.paused) mainVideo.play()?.catch(() => syncMainPlayBtn());
      else mainVideo.pause();
    } else {
      virtualPlaying = !virtualPlaying;
      syncMainPlayBtn();
    }
  }

  // Controls
  document.getElementById('btn-play').addEventListener('click', togglePlayActive);
  document.getElementById('btn-step-back').addEventListener('click', () => { pauseMain(); seekMain(getCurrentMainTime() - 1 / 24); });
  document.getElementById('btn-step-fwd').addEventListener('click', () => { pauseMain(); seekMain(getCurrentMainTime() + 1 / 24); });
  document.getElementById('btn-speed-half').addEventListener('click', e => {
    const el = e.currentTarget;
    const on = !el.classList.contains('active');
    el.classList.toggle('active', on); document.getElementById('btn-speed-quarter').classList.remove('active');
    virtualSpeed = on ? 0.5 : 1.0; mainVideo.playbackRate = virtualSpeed;
  });
  document.getElementById('btn-speed-quarter').addEventListener('click', e => {
    const el = e.currentTarget;
    const on = !el.classList.contains('active');
    el.classList.toggle('active', on); document.getElementById('btn-speed-half').classList.remove('active');
    virtualSpeed = on ? 0.25 : 1.0; mainVideo.playbackRate = virtualSpeed;
  });
  document.getElementById('btn-loop-hook').addEventListener('click', e => {
    hookLoop = !hookLoop; e.currentTarget.classList.toggle('active', hookLoop);
  });
  document.getElementById('heat-opacity').addEventListener('input', e => {
    heatOpacity = parseInt(e.target.value, 10) / 100;
    if (heatOpacity > 0.01) lastNonZeroHeatOpacity = heatOpacity;
    document.getElementById('heat-pct').textContent = e.target.value + '%';
    updateMainVisuals(getCurrentMainTime());
    if (duelPlayers.length) refreshDuelHeatmaps(true);
  });
  document.getElementById('heat-mode').addEventListener('change', e => {
    heatMode = e.target.value;
    updateMainVisuals(getCurrentMainTime());
    if (duelPlayers.length) refreshDuelHeatmaps(true);
  });
  document.getElementById('hud-platform').value = hudPlatform;
  document.getElementById('hud-platform').addEventListener('change', e => {
    hudPlatform = e.target.value;
    renderSafeZoneHUD(mainHud, hudPlatform);
    updateMainVisuals(getCurrentMainTime());
    if (duelPlayers.length) refreshDuelHeatmaps(true);
  });
  document.getElementById('btn-hook-zoom').addEventListener('click', () => {
    if (getClipDur(VIDEOS[activeIdx]) <= 5.0) return;
    hookZoom = true;
    document.getElementById('btn-hook-zoom').classList.add('active');
    document.getElementById('btn-full-zoom').classList.remove('active');
    drawAllStaticTracks(); drawPlayheads(getCurrentMainTime());
  });
  document.getElementById('btn-full-zoom').addEventListener('click', () => {
    hookZoom = false;
    document.getElementById('btn-full-zoom').classList.add('active');
    document.getElementById('btn-hook-zoom').classList.remove('active');
    drawAllStaticTracks(); drawPlayheads(getCurrentMainTime());
  });

  // Duel transport
  document.getElementById('duel-play').addEventListener('click', () => {
    if (!duelPlayers.length) return;
    const m = duelPlayers[duelMasterIdx] || duelPlayers[0];
    if (m.hasMp4) {
      const shouldPlay = m.video.paused;
      duelPlayers.forEach(p => {
        if (!p.hasMp4) return;
        if (shouldPlay) p.video.play()?.catch(() => {});
        else p.video.pause();
      });
      document.getElementById('duel-play').textContent = shouldPlay ? '⏸ Pause All' : '▶ Sync Play All';
    } else {
      duelVirtualPlaying = !duelVirtualPlaying;
      document.getElementById('duel-play').textContent = duelVirtualPlaying ? '⏸ Pause All' : '▶ Sync Play All';
    }
  });
  document.getElementById('duel-half').addEventListener('click', e => {
    const el = e.currentTarget;
    const on = !el.classList.contains('active');
    el.classList.toggle('active', on);
    duelSpeed = on ? 0.5 : 1.0;
    duelPlayers.forEach(p => { if (p.hasMp4) p.video.playbackRate = duelSpeed; });
  });
  document.getElementById('duel-hook-loop').addEventListener('click', e => {
    duelHookLoop = !duelHookLoop; e.currentTarget.classList.toggle('active', duelHookLoop);
  });

  // Pro-Editor Keyboard Shortcuts
  window.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (e.target && e.target.isContentEditable)) return;

    if (e.code === 'Space') { e.preventDefault(); togglePlayActive(); }
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault();
      const delta = (e.shiftKey ? 1.0 : 1 / 24) * (e.key === 'ArrowRight' ? 1 : -1);
      if (activeTab === 'duel' && duelPlayers.length) {
        pauseDuel();
        const m = duelPlayers[duelMasterIdx] || duelPlayers[0];
        const nextT = Math.max(0, (m.hasMp4 ? m.video.currentTime : duelVirtualTime) + delta);
        duelVirtualTime = Math.min(m.dur, nextT);
        duelPlayers.forEach((p, idx) => {
          const pt = Math.min(nextT, Math.max(0, p.dur - 0.05));
          if (p.hasMp4 && p.video.readyState >= 1) p.video.currentTime = pt;
          else renderProceduralFrame(p.bg, VIDEOS[idx], pt);
          renderHeatmap(pt, salCache.get(idx) || null, p.heat, true);
        });
        document.getElementById('duel-clock').textContent = fmtTime(duelVirtualTime);
      } else {
        pauseMain(); seekMain(getCurrentMainTime() + delta);
      }
    } else if (e.key === 'h' || e.key === 'H') {
      const slider = document.getElementById('heat-opacity');
      heatOpacity = heatOpacity > 0.01 ? 0.0 : (lastNonZeroHeatOpacity || 0.65);
      const pct = Math.round(heatOpacity * 100);
      slider.value = String(pct);
      document.getElementById('heat-pct').textContent = pct + '%';
      const sWrap = document.getElementById('heat-slider-wrap');
      if (window.M3X && sWrap) {
        try { window.M3X.getInstance(sWrap, 'slider')?.setValue(pct); } catch (_e) {}
      }
      updateMainVisuals(getCurrentMainTime());
      if (duelPlayers.length) refreshDuelHeatmaps(true);
    } else if (e.key === 'z' || e.key === 'Z') {
      if (hookZoom) document.getElementById('btn-full-zoom').click();
      else document.getElementById('btn-hook-zoom').click();
    } else if (e.key === 'l' || e.key === 'L') {
      if (activeTab === 'duel') document.getElementById('duel-hook-loop').click();
      else document.getElementById('btn-loop-hook').click();
    } else if (e.key === '1') switchTab('autopsy');
    else if (e.key === '2') switchTab('duel');
    else if (e.key === '3') switchTab('council');
    else if (e.key === '4') switchTab('calibration');
  });

  window.addEventListener('resize', () => {
    if (resizeRaf) return;
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = 0;
      if (activeTab === 'autopsy') { drawAllStaticTracks(); drawPlayheads(getCurrentMainTime()); }
      if (activeTab === 'council') drawArousalHist(VIDEOS[activeIdx]);
    });
  });

  // Init
  renderCalibrationTab();
  loadVariant(0);
  requestAnimationFrame(tickLoop);
})();
</script>
</body>
</html>
"""


def build_war_room_html(
    videos: List[Dict[str, Any]],
    output_path: str | Path,
    calibration_report: Optional[Dict[str, Any]] = None,
    target_platform: str = "UNIVERSAL",
    embed_threshold_mb: float = 28.0,
) -> Path:
    """Builds a self-contained offline Viral Telemetry War Room HTML5 report."""
    if not videos:
        raise ValueError("build_war_room_html requires at least 1 video telemetry dict.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_mp4_bytes = 0
    for v in videos:
        mp = v.get("proxy_mp4_path")
        if mp and Path(mp).exists():
            total_mp4_bytes += Path(mp).stat().st_size
    est_b64_mb = (total_mp4_bytes * 1.35) / (1024 ** 2)
    use_external = (len(videos) > 4) or (est_b64_mb > embed_threshold_mb)

    media_scripts: List[str] = []
    cleaned_videos: List[Dict[str, Any]] = []
    media_dir = out_path.parent / "media"

    for idx, v in enumerate(videos):
        v_copy = {k: val for k, val in v.items() if k != "proxy_mp4_path"}
        mp = v.get("proxy_mp4_path")
        if mp and Path(mp).exists():
            mp_path = Path(mp)
            if use_external:
                media_dir.mkdir(parents=True, exist_ok=True)
                dst_mp4 = media_dir / f"v{idx}.mp4"
                if mp_path.resolve() != dst_mp4.resolve():
                    shutil.copy2(mp_path, dst_mp4)
                v_copy["media_mode"] = "external"
                v_copy["external_src"] = f"./media/v{idx}.mp4"
            else:
                b64 = _encode_file_b64(mp_path)
                media_scripts.append(f'<script type="application/octet-stream" id="mp4-v{idx}">{b64}</script>')
                v_copy["media_mode"] = "inline"
        else:
            v_copy["media_mode"] = "synthetic"
        cleaned_videos.append(v_copy)

    payload = {
        "target_platform": target_platform.upper() if target_platform.upper() in SAFE_ZONES_2026["platforms"] else "UNIVERSAL",
        "safe_zones": SAFE_ZONES_2026,
        "calibration": calibration_report,
        "videos": cleaned_videos,
    }

    doc = _WAR_ROOM_TEMPLATE.replace("__MEDIA_SCRIPTS__", "\n".join(media_scripts)).replace(
        "__PAYLOAD_JSON__", _safe_json_for_script(payload)
    )
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def build_concepts_html(
    scored_concepts: List[Dict[str, Any]],
    niche: str,
    output_path: str | Path,
) -> Path:
    """Generates a sleek M3X Material 3 Expressive Loop-1 Concept Killer dashboard (None-safe)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    badge_styles = {
        "GREENLIGHT_SHOOT": ("rgba(16,185,129,0.16)", "#059669", "rgba(16,185,129,0.45)"),
        "REWRITE_HOOK": ("rgba(245,158,11,0.16)", "#B45309", "rgba(245,158,11,0.45)"),
        "KILLED": ("rgba(239,68,68,0.14)", "#DC2626", "rgba(239,68,68,0.4)"),
    }
    rows_html = []
    for c in scored_concepts:
        v = str(c.get("verdict") or "KILLED")
        bg, fg, bd = badge_styles.get(v, badge_styles["KILLED"])
        dms = ", ".join(f'“{html.escape(str(m))}”' for m in (c.get("dm_samples") or [])) or "—"
        crit = " · ".join(html.escape(str(x)) for x in (c.get("top_critiques") or [])[:2])
        rank_i = int(c.get("rank") or 0)
        score_f = float(c.get("final_score") or 0.0)
        dm_pct = float(c.get("dm_send_rate_6p") or 0.0) * 100.0
        duel_raw = c.get("duel_win_rate")
        duel_val = -1.0 if duel_raw is None else float(duel_raw) * 100.0
        duel_txt = "—" if duel_raw is None else f"{duel_val:.0f}%"
        h_raw = c.get("hook_surprisal_bits")
        h_val = -1.0 if h_raw is None else float(h_raw)
        h_txt = "—" if h_raw is None else f"{h_val:.1f}b"
        rows_html.append(
            f'<tr data-verdict="{html.escape(v)}">'
            f'<td class="m3-table__cell--numeric mono" data-value="{rank_i}">{rank_i}</td>'
            f'<td data-value="{html.escape(v)}"><span class="m3-table__pill verdict-pill v-{html.escape(v)}" style="background:{bg};color:{fg};border:1px solid {bd}">{html.escape(v)}</span></td>'
            f'<td><strong>{html.escape(str(c.get("hook_line") or ""))}</strong><br><span style="color:var(--md-sys-color-on-surface-variant,#94A3B8);font-size:11.5px">{html.escape(str(c.get("premise") or ""))}</span></td>'
            f'<td class="m3-table__cell--numeric mono" data-value="{score_f:.4f}">{score_f:.3f}</td>'
            f'<td class="m3-table__cell--numeric mono" data-value="{dm_pct:.1f}">{dm_pct:.0f}%</td>'
            f'<td class="m3-table__cell--numeric mono" data-value="{h_val:.2f}">{h_txt}</td>'
            f'<td class="m3-table__cell--numeric mono" data-value="{duel_val:.1f}">{duel_txt}</td>'
            f'<td style="font-size:11.5px"><span class="dm-sample">{dms}</span><br><span style="color:var(--md-sys-color-outline,#64748B)">{crit}</span></td>'
            f"</tr>"
        )

    total_n = max(1, len(scored_concepts))
    green_n = sum(1 for c in scored_concepts if c.get("verdict") == "GREENLIGHT_SHOOT")
    rewrite_n = sum(1 for c in scored_concepts if c.get("verdict") == "REWRITE_HOOK")
    kill_n = sum(1 for c in scored_concepts if c.get("verdict") == "KILLED")
    green_pct = int(round((green_n / total_n) * 100))

    page = f"""<!DOCTYPE html>
<html lang="en" data-m3-theme="dark" data-m3-scheme="ocean" data-m3-motion="expressive">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Loop 1 — Pre-Shoot Concept Killer</title>
<link rel="stylesheet" href="https://m3x.umer.ai/cdn/v1/m3x.min.css">
<style>
body {{ margin: 0; background: var(--md-sys-color-surface, #0B0F14); color: var(--md-sys-color-on-surface, #E2E8F0); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; font-size: 13px; }}
.wrap {{ max-width: 1380px; margin: 0 auto; padding: 16px 20px 48px; }}
.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }}
.m3-icon {{ width: 20px; height: 20px; fill: currentColor; flex-shrink: 0; }}
.kpi-val {{ font-size: 28px; font-weight: 800; line-height: 1.1; margin: 6px 0 8px; }}
.verdict-pill {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-weight: 700; font-size: 10.5px; letter-spacing: 0.02em; white-space: nowrap; }}
.dm-sample {{ color: #059669; font-weight: 600; }}
[data-m3-theme="dark"] .v-GREENLIGHT_SHOOT, [data-m3-theme="dark"] .dm-sample {{ color: #6EE7B7; }}
[data-m3-theme="dark"] .v-REWRITE_HOOK {{ color: #FCD34D; }}
[data-m3-theme="dark"] .v-KILLED {{ color: #FCA5A5; }}
.kpi-card {{ padding: 14px 16px; }}
</style>
</head>
<body>
<header class="m3-app-bar m3-app-bar--sticky">
  <div class="m3-app-bar__row">
    <div class="m3-app-bar__title-group">
      <h1 class="m3-app-bar__title" style="font-size:16px;font-weight:700;">Loop 1 · Pre-Shoot Concept Killer</h1>
    </div>
    <div class="m3-app-bar__trailing">
      <button type="button" class="m3-icon-button m3-icon-button--tonal" data-m3-sheet-open="#appearance-sheet" aria-label="Appearance settings">
        <svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3a9 9 0 0 0 0 18c.83 0 1.5-.67 1.5-1.5 0-.39-.15-.74-.39-1.01-.23-.26-.38-.61-.38-.99 0-.83.67-1.5 1.5-1.5H16c2.76 0 5-2.24 5-5 0-4.42-4.03-8-9-8z"/></svg>
      </button>
    </div>
  </div>
</header>

<main class="wrap">
  <section class="m3-layout-grid" style="row-gap:var(--md-sys-spacing-4, 16px);margin-bottom:18px;">
    <article class="m3-card m3-card--elevated m3-col-span-4 kpi-card">
      <span class="m3-badge m3-badge--large m3-badge--primary">Greenlight Shoot</span>
      <div class="kpi-val mono">{green_n} <span style="font-size:14px;color:var(--md-sys-color-on-surface-variant,#94A3B8)">/ {len(scored_concepts)} ({green_pct}%)</span></div>
      <div class="m3-progress m3-progress--wavy" role="progressbar" aria-label="Greenlight ratio" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{green_pct}">
        <div class="m3-progress__linear" aria-hidden="true">
          <div class="m3-progress__active"><svg class="m3-progress__wave-svg" viewBox="0 0 1600 12" width="1600" height="12"><path class="m3-progress__wave-path"/></svg></div>
          <div class="m3-progress__active-secondary"></div>
          <div class="m3-progress__track"><span class="m3-progress__stop"></span></div>
        </div>
      </div>
    </article>
    <article class="m3-card m3-card--filled m3-col-span-4 kpi-card">
      <span class="m3-badge m3-badge--large m3-badge--secondary">Rewrite Hook</span>
      <div class="kpi-val mono">{rewrite_n}</div>
      <div style="color:var(--md-sys-color-on-surface-variant,#94A3B8);font-size:12px;">Niche: <strong>{html.escape(niche)}</strong></div>
    </article>
    <article class="m3-card m3-card--outlined m3-col-span-4 kpi-card">
      <span class="m3-badge m3-badge--large m3-badge--tonal">Killed Before Filming</span>
      <div class="kpi-val mono">{kill_n}</div>
      <div style="color:var(--md-sys-color-on-surface-variant,#94A3B8);font-size:12px;">Filtered out before spending edit hours</div>
    </article>
  </section>

  <div class="m3-chip-group" role="group" aria-label="Filter concepts by verdict" id="verdict-filters" style="margin-bottom:14px;">
    <button type="button" class="m3-chip m3-chip--filter is-selected m3-state-layer" data-m3-chip="filter" data-m3-ripple aria-pressed="true" data-filter="ALL"><span class="m3-chip__check" aria-hidden="true"><svg class="m3-icon" viewBox="0 0 24 24"><path d="M5 12.5 9.5 17 19 7"/></svg></span><span class="m3-chip__label">All ({len(scored_concepts)})</span></button>
    <button type="button" class="m3-chip m3-chip--filter m3-state-layer" data-m3-chip="filter" data-m3-ripple aria-pressed="false" data-filter="GREENLIGHT_SHOOT"><span class="m3-chip__check" aria-hidden="true"><svg class="m3-icon" viewBox="0 0 24 24"><path d="M5 12.5 9.5 17 19 7"/></svg></span><span class="m3-chip__label">Greenlight ({green_n})</span></button>
    <button type="button" class="m3-chip m3-chip--filter m3-state-layer" data-m3-chip="filter" data-m3-ripple aria-pressed="false" data-filter="REWRITE_HOOK"><span class="m3-chip__check" aria-hidden="true"><svg class="m3-icon" viewBox="0 0 24 24"><path d="M5 12.5 9.5 17 19 7"/></svg></span><span class="m3-chip__label">Rewrite ({rewrite_n})</span></button>
    <button type="button" class="m3-chip m3-chip--filter m3-state-layer" data-m3-chip="filter" data-m3-ripple aria-pressed="false" data-filter="KILLED"><span class="m3-chip__check" aria-hidden="true"><svg class="m3-icon" viewBox="0 0 24 24"><path d="M5 12.5 9.5 17 19 7"/></svg></span><span class="m3-chip__label">Killed ({kill_n})</span></button>
  </div>

  <div class="m3-table-container m3-table-container--sticky" tabindex="0" role="region" aria-labelledby="concepts-tbl-cap">
    <table class="m3-table m3-table--sticky-header" data-m3-table id="concepts-table">
      <caption id="concepts-tbl-cap" class="m3-table__caption">Evaluated Pre-Shoot Concepts — click any column header to sort</caption>
      <thead>
        <tr>
          <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number" aria-sort="ascending"><button type="button" class="m3-table__sort-btn">#</button></th>
          <th scope="col" data-m3-sort data-type="text"><button type="button" class="m3-table__sort-btn">Verdict</button></th>
          <th scope="col">Hook &amp; Premise</th>
          <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">Score</button></th>
          <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">DM %</button></th>
          <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">Hook Bits</button></th>
          <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">Duel</button></th>
          <th scope="col">Sample DMs / Critique</th>
        </tr>
      </thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
    <div class="m3-table__status" role="status" aria-live="polite"></div>
  </div>
</main>

<div id="appearance-sheet" class="m3-sheet m3-sheet--side m3-sheet--trailing" role="dialog" aria-modal="true" aria-labelledby="sheet-title" hidden>
  <div class="m3-sheet__scrim" aria-hidden="true"></div>
  <div class="m3-sheet__panel">
    <div class="m3-sheet__header">
      <h2 id="sheet-title" class="m3-sheet__title">Appearance</h2>
      <button type="button" class="m3-sheet__close" aria-label="Close" data-m3-sheet-close>✕</button>
    </div>
    <div class="m3-sheet__body">
      <section class="m3-theme-controller" data-m3-theme-controller aria-label="Theme and motion settings"></section>
    </div>
  </div>
</div>

<script src="https://m3x.umer.ai/cdn/v1/m3x.min.js"></script>
<script>
(() => {{
  if (window.M3X) {{
    try {{ window.M3X.initTheme(); window.M3X.init(); }} catch (_e) {{}}
  }}
  const chips = Array.from(document.querySelectorAll('#verdict-filters [data-filter]'));
  const rows = Array.from(document.querySelectorAll('#concepts-table tbody tr'));
  chips.forEach(chip => chip.addEventListener('click', () => {{
    const val = chip.dataset.filter;
    chips.forEach(c => {{
      const on = c === chip;
      c.classList.toggle('is-selected', on);
      c.setAttribute('aria-pressed', on ? 'true' : 'false');
    }});
    rows.forEach(tr => {{
      tr.hidden = (val !== 'ALL' && tr.dataset.verdict !== val);
    }});
  }}));
}})();
</script>
</body></html>"""
    out_path.write_text(page, encoding="utf-8")
    return out_path


_THUMBNAILS_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-m3-theme="dark" data-m3-scheme="neutral" data-m3-motion="expressive">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroLab — Universal Visual Cover &amp; Thumbnail Lab</title>
<link rel="stylesheet" href="https://m3x.umer.ai/cdn/v1/m3x.min.css">
<style>
:root {
  --bg: var(--md-sys-color-surface, #0E1116);
  --card: var(--md-sys-color-surface-container-low, #141922);
  --card-2: var(--md-sys-color-surface-container, #1B222E);
  --border: var(--md-sys-color-outline-variant, rgba(255,255,255,0.09));
  --text: var(--md-sys-color-on-surface, #E2E8F0);
  --muted: var(--md-sys-color-on-surface-variant, #8B95A5);
  --dim: var(--md-sys-color-outline, #5F6B7E);
  --accent: var(--md-sys-color-primary, #CBD5E1);
  --emerald: #10B981;
  --emerald-bg: rgba(16,185,129,0.09);
  --crimson: #EF4444;
  --crimson-bg: rgba(239,68,68,0.10);
  --amber: #F59E0B;
  --amber-bg: rgba(245,158,11,0.10);
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0; background: var(--bg); color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  font-size: 13px; line-height: 1.45;
}
.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
.wrap { max-width: 1520px; margin: 0 auto; padding: 14px 18px 48px; }
.m3-icon { width: 20px; height: 20px; fill: currentColor; flex-shrink: 0; }
.tl-actions { display: flex; align-items: center; gap: 8px; }
.brand-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--text); opacity: 0.75; display: inline-block; margin-right: 6px; }
.pad { padding: 14px 16px; }
.submeta { color: var(--muted); font-size: 11.5px; margin-top: 4px; }
.card-title { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin-bottom: 10px; }

/* Executive Winner Strip */
.exec-strip { display: grid; grid-template-columns: 1.25fr 1fr 1.5fr; gap: 14px; margin-bottom: 12px; align-items: start; }
.winner-pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px; background: var(--card-2); border: 1px solid rgba(16,185,129,0.32); color: #059669; font-weight: 700; font-size: 12px; }
[data-m3-theme="dark"] .winner-pill, [data-m3-theme="dark"] .v-TOP_CONTENDER { color: #6EE7B7; }
[data-m3-theme="dark"] .v-FIX_BEFORE_PUBLISH, [data-m3-theme="dark"] .sev-MED { color: #FCD34D; }
[data-m3-theme="dark"] .v-KILL_OR_REDESIGN, [data-m3-theme="dark"] .sev-HIGH { color: #FCA5A5; }
.shortlist-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.sl-chip { padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 600; background: var(--card-2); border: 1px solid var(--border); color: var(--text); cursor: pointer; }
.sl-chip:hover { border-color: var(--accent); }
.meta-box { border-left: 1px solid var(--border); border-right: 1px solid var(--border); padding: 0 14px; }
.meta-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
.meta-tile { background: var(--card-2); border: 1px solid var(--border); border-radius: 8px; padding: 6px 9px; }
.meta-tile .k { font-size: 10px; color: var(--dim); text-transform: uppercase; }
.meta-tile .v { font-size: 15px; font-weight: 800; color: var(--text); }
.fix-mini { display: flex; gap: 7px; align-items: baseline; padding: 5px 8px; border-radius: 7px; background: var(--card-2); border: 1px solid var(--border); font-size: 11.5px; margin-bottom: 5px; }
.sev-HIGH { color: #DC2626; font-weight: 800; font-size: 10px; white-space: nowrap; }
.sev-MED { color: #B45309; font-weight: 800; font-size: 10px; white-space: nowrap; }
.sev-LOW { color: var(--muted); font-weight: 700; font-size: 10px; white-space: nowrap; }

/* Variant Selector Strip */
.variant-strip { display: flex; gap: 10px; overflow-x: auto; padding: 4px 2px 10px; margin-bottom: 10px; }
.v-card {
  flex: 0 0 auto; width: 148px; background: var(--card); border: 1px solid var(--border);
  border-radius: 10px; padding: 7px; cursor: pointer; transition: border-color .15s, transform .12s;
  text-align: left; color: var(--text);
}
.v-card:hover { border-color: var(--accent); transform: translateY(-1px); }
.v-card.active { border: 2px solid var(--accent); }
.v-thumb-box { width: 100%; height: 78px; display: flex; align-items: center; justify-content: center; background: #0B0F14; border-radius: 6px; overflow: hidden; margin-bottom: 5px; }
.v-thumb-box img { max-width: 100%; max-height: 100%; object-fit: contain; display: block; }
.v-name { font-size: 11px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.v-sub { font-size: 10px; color: var(--muted); display: flex; justify-content: space-between; margin-top: 2px; }

/* Lab Split Layout */
.lab-grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 14px; align-items: start; }
.stage-bg {
  min-height: 290px; padding: 20px; border-radius: 12px; display: flex; align-items: center; justify-content: center;
  background: #0F0F0F; border: 1px solid var(--border); transition: background .2s ease; overflow: hidden;
}
.stage-bg.light-mode { background: #FFFFFF; border-color: #CBD5E1; }
.stage-wrap { position: relative; display: inline-block; max-width: 100%; line-height: 0; border-radius: 8px; overflow: hidden; box-shadow: 0 8px 26px rgba(0,0,0,0.35); transition: width .2s ease; }
.stage-wrap img { display: block; width: 100%; height: auto; max-height: 520px; }
.stage-wrap.squint-on img { image-rendering: auto; filter: blur(0.45px); }
.stage-wrap canvas { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.ctrl-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 12px; }
.ctrl-select { background: var(--card-2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 12px; }
.kbd-bar { display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px; color: var(--dim); margin: 8px 0 10px; }
.kbd-bar kbd { background: var(--card-2); border: 1px solid var(--border); border-radius: 4px; padding: 1px 5px; font-family: var(--mono); color: var(--text); }

/* Physics Breakdown Bars */
.p-row { display: grid; grid-template-columns: 155px 1fr 48px; gap: 8px; align-items: center; margin-bottom: 8px; font-size: 12px; }
.p-track { height: 9px; border-radius: 999px; background: var(--card-2); overflow: hidden; border: 1px solid var(--border); }
.p-fill { height: 100%; border-radius: 999px; transition: width .25s ease; }
.comp-box { background: var(--card-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; margin: 12px 0; font-size: 12px; }
.verdict-pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 10px; letter-spacing: 0.02em; white-space: nowrap; }
.v-TOP_CONTENDER { background: var(--emerald-bg); color: #059669; border: 1px solid rgba(16,185,129,0.45); }
.v-FIX_BEFORE_PUBLISH { background: var(--amber-bg); color: #B45309; border: 1px solid rgba(245,158,11,0.45); }
.v-KILL_OR_REDESIGN { background: var(--crimson-bg); color: #DC2626; border: 1px solid rgba(239,68,68,0.45); }

/* Feed Simulator */
.feed-stage { border-radius: 14px; padding: 18px; background: #0F0F0F; color: #F1F5F9; border: 1px solid var(--border); margin-top: 12px; }
.feed-stage.light-mode { background: #FFFFFF; color: #0F172A; border-color: #CBD5E1; }
.feed-grid { display: grid; gap: 16px; }
.feed-yt { grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); }
.feed-grid34 { grid-template-columns: repeat(auto-fill, minmax(185px, 1fr)); gap: 4px; }
.feed-og { grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); }
.feed-pin { column-count: 3; column-gap: 14px; display: block; }
.feed-pin .feed-card { break-inside: avoid; margin-bottom: 14px; }
.feed-mob { grid-template-columns: repeat(auto-fill, minmax(168px, 168px)); justify-content: start; gap: 12px; }
.feed-card { border-radius: 10px; overflow: hidden; border: 1px solid rgba(148,163,184,0.18); background: rgba(128,128,128,0.06); }
.feed-card.is-cand { border-color: rgba(255,255,255,0.28); }
.feed-media { position: relative; width: 100%; overflow: hidden; background: #000; }
.feed-media img { width: 100%; height: 100%; object-fit: cover; display: block; }
.feed-badge { position: absolute; right: 6px; bottom: 6px; background: rgba(0,0,0,0.82); color: #FFF; font-size: 10px; font-weight: 700; padding: 1px 5px; border-radius: 4px; font-family: var(--mono); }
.feed-tag { position: absolute; left: 6px; top: 6px; background: rgba(15,23,42,0.82); color: #F1F5F9; border: 1px solid rgba(255,255,255,0.18); font-size: 9.5px; font-weight: 700; padding: 1px 6px; border-radius: 4px; backdrop-filter: blur(4px); }
.feed-tag.comp { background: rgba(15,23,42,0.68); color: #CBD5E1; border-color: rgba(255,255,255,0.12); }
.feed-meta { padding: 8px 10px; font-size: 12px; }
.feed-title { font-weight: 700; line-height: 1.25; margin-bottom: 3px; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.feed-sub { font-size: 11px; opacity: 0.7; }

/* Swap-Consistency Matrix */
.mx-table { border-collapse: collapse; width: 100%; font-size: 11.5px; }
.mx-table th, .mx-table td { border: 1px solid var(--border); padding: 7px 8px; text-align: center; }
.mx-cell { cursor: pointer; font-weight: 700; }
.mx-win { background: var(--emerald-bg); color: #059669; }
.mx-split { background: var(--amber-bg); color: #B45309; }
.mx-loss { background: var(--crimson-bg); color: #DC2626; }
[data-m3-theme="dark"] .mx-win { color: #6EE7B7; }
[data-m3-theme="dark"] .mx-split { color: #FCD34D; }
[data-m3-theme="dark"] .mx-loss { color: #FCA5A5; }
.mx-self { background: var(--card-2); color: var(--dim); }
#duel-detail { margin-top: 10px; background: var(--card-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; font-size: 12px; }

@media (max-width: 1060px) {
  .exec-strip, .lab-grid { grid-template-columns: 1fr; }
  .meta-box { border: none; padding: 0; }
  .feed-pin { column-count: 2; }
}
</style>
</head>
<body>
<header class="m3-app-bar m3-app-bar--sticky">
  <div class="m3-app-bar__row">
    <h1 class="m3-app-bar__title" style="display:flex;align-items:center;font-size:15px;font-weight:700;letter-spacing:0.02em;gap:8px;">
      <span class="brand-dot"></span>NeuroLab · Universal Visual Cover &amp; Thumbnail Lab
      <span class="m3-badge m3-badge--large m3-badge--secondary" id="header-surface-badge">AUTO</span>
    </h1>
    <div class="m3-app-bar__trailing tl-actions">
      <button type="button" class="m3-button m3-button--tonal m3-button--xs" id="btn-export-md">
        <span class="m3-button__label">⬇ Export Fix Cut-List (.md)</span>
      </button>
      <button type="button" class="m3-icon-button m3-icon-button--tonal" data-m3-sheet-open="#appearance-sheet" aria-label="Appearance settings">
        <svg class="m3-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3a9 9 0 0 0 0 18c.83 0 1.5-.67 1.5-1.5 0-.39-.15-.74-.39-1.01-.23-.26-.38-.61-.38-.99 0-.83.67-1.5 1.5-1.5H16c2.76 0 5-2.24 5-5 0-4.42-4.03-8-9-8z"/></svg>
      </button>
    </div>
  </div>
</header>

<main class="wrap">
  <article class="m3-card m3-card--elevated pad exec-strip">
    <div id="thumb-winner"></div>
    <div class="meta-box" id="thumb-tournament-meta"></div>
    <div>
      <div class="card-title" style="margin-bottom:6px;"><span>Top Surgical Fixes (Active Cover)</span><span class="mono" id="active-cover-score"></span></div>
      <div id="thumb-top-fixes"></div>
    </div>
  </article>

  <div class="m3-tabs" id="thumb-tabs">
    <div class="m3-tabs__tablist" role="tablist" aria-label="Thumbnail Lab views">
      <button type="button" id="tab-lab" class="m3-tabs__tab m3-state-layer is-active active" role="tab" aria-selected="true" aria-controls="panel-lab" data-tab="lab" tabindex="0"><span class="m3-tabs__content">Visual Lab &amp; Inspector</span></button>
      <button type="button" id="tab-feed" class="m3-tabs__tab m3-state-layer" role="tab" aria-selected="false" aria-controls="panel-feed" data-tab="feed" tabindex="-1"><span class="m3-tabs__content">Multi-Platform Feed Simulator</span></button>
      <button type="button" id="tab-matrix" class="m3-tabs__tab m3-state-layer" role="tab" aria-selected="false" aria-controls="panel-matrix" data-tab="matrix" tabindex="-1"><span class="m3-tabs__content">Leaderboard &amp; Swap-Duel Matrix</span></button>
      <span class="m3-tabs__indicator" aria-hidden="true"></span>
    </div>

    <div class="kbd-bar">
      <span><kbd>H</kbd> Heatmap</span>
      <span><kbd>U</kbd> UI &amp; Crop HUD</span>
      <span><kbd>O</kbd> OCR Boxes</span>
      <span><kbd>M</kbd> Mobile Squint</span>
      <span><kbd>←</kbd>/<kbd>→</kbd> Next/Prev Cover</span>
      <span><kbd>1</kbd>–<kbd>3</kbd> Tabs</span>
    </div>

    <div class="m3-tabs__panels">
      <!-- PANEL 1: VISUAL LAB -->
      <section id="panel-lab" class="m3-tabs__panel" role="tabpanel" aria-labelledby="tab-lab">
        <div class="variant-strip" id="variant-strip"></div>
        <div class="lab-grid">
          <article class="m3-card m3-card--elevated pad">
            <div class="card-title">
              <span id="stage-label">Cover</span>
              <span class="mono" id="stage-dims"></span>
            </div>
            <div class="stage-bg" id="stage-bg">
              <div class="stage-wrap" id="stage-wrap">
                <img id="stage-img" alt="Selected visual cover">
                <canvas id="stage-heat"></canvas>
                <canvas id="stage-hud"></canvas>
              </div>
            </div>
            <div class="ctrl-bar">
              <select id="hud-surface" class="ctrl-select" aria-label="Surface HUD preset"></select>
              <button type="button" class="m3-chip m3-chip--filter m3-state-layer" data-m3-chip="filter" id="chip-squint" aria-pressed="false"><span class="m3-chip__label">Mobile Squint</span></button>
              <button type="button" class="m3-chip m3-chip--filter is-selected m3-state-layer" data-m3-chip="filter" id="chip-bg-dark" aria-pressed="true"><span class="m3-chip__label">Dark #0F0F0F</span></button>
              <button type="button" class="m3-chip m3-chip--filter m3-state-layer" data-m3-chip="filter" id="chip-bg-light" aria-pressed="false"><span class="m3-chip__label">Light #FFFFFF</span></button>
              <button type="button" class="m3-chip m3-chip--filter is-selected m3-state-layer" data-m3-chip="filter" id="chip-hud" aria-pressed="true"><span class="m3-chip__label">UI &amp; Crop HUD</span></button>
              <button type="button" class="m3-chip m3-chip--filter is-selected m3-state-layer" data-m3-chip="filter" id="chip-ocr" aria-pressed="true"><span class="m3-chip__label">OCR Boxes</span></button>
            </div>
            <div style="margin-top:12px;">
              <div class="m3-slider" id="heat-slider-wrap" data-m3-slider data-unit="%">
                <div class="m3-slider__header">
                  <label class="m3-slider__label" for="heat-opacity" style="font-size:11.5px;color:var(--muted)">Eye-Tracking Heatmap Opacity</label>
                  <span class="m3-slider__output mono" id="heat-pct" style="font-size:11.5px">55%</span>
                </div>
                <div class="m3-slider__control">
                  <input class="m3-slider__native" id="heat-opacity" type="range" min="0" max="100" value="55">
                  <div class="m3-slider__track-wrap" aria-hidden="true">
                    <div class="m3-slider__track m3-slider__active"></div>
                    <div class="m3-slider__track m3-slider__inactive--end"></div>
                    <div class="m3-slider__thumb"><span class="m3-slider__handle"></span><span class="m3-slider__value-label">55%</span></div>
                  </div>
                </div>
              </div>
            </div>
          </article>

          <article class="m3-card m3-card--elevated pad">
            <div class="card-title"><span>Pre-Attentive Visual Physics</span><span class="mono" id="physics-total"></span></div>
            <div id="physics-bars"></div>
            <div class="comp-box" id="complementarity-box"></div>
            <div class="card-title" style="margin-top:10px;"><span>Design Fixes &amp; Winning Elements</span></div>
            <div id="fixes-list"></div>
          </article>
        </div>
      </section>

      <!-- PANEL 2: MULTI-PLATFORM FEED SIMULATOR -->
      <section id="panel-feed" class="m3-tabs__panel" role="tabpanel" aria-labelledby="tab-feed" hidden>
        <div class="ctrl-bar" style="margin-top:0;justify-content:space-between;">
          <div class="m3-chip-group" role="group" aria-label="Feed layout" id="feed-layout-chips">
            <button type="button" class="m3-chip m3-chip--filter is-selected m3-state-layer" data-layout="yt" aria-pressed="true"><span class="m3-chip__label">YouTube / Video Feed</span></button>
            <button type="button" class="m3-chip m3-chip--filter m3-state-layer" data-layout="grid34" aria-pressed="false"><span class="m3-chip__label">IG / TikTok 3:4 Grid</span></button>
            <button type="button" class="m3-chip m3-chip--filter m3-state-layer" data-layout="og" aria-pressed="false"><span class="m3-chip__label">Web Article / OG / Discover</span></button>
            <button type="button" class="m3-chip m3-chip--filter m3-state-layer" data-layout="pin" aria-pressed="false"><span class="m3-chip__label">Pinterest 2-Col Masonry</span></button>
            <button type="button" class="m3-chip m3-chip--filter m3-state-layer" data-layout="mob" aria-pressed="false"><span class="m3-chip__label">Mobile 168px Narrow</span></button>
          </div>
          <div class="m3-chip-group" role="group" aria-label="Feed theme">
            <button type="button" class="m3-chip m3-chip--filter is-selected m3-state-layer" id="feed-dark" aria-pressed="true"><span class="m3-chip__label">Dark #0F0F0F</span></button>
            <button type="button" class="m3-chip m3-chip--filter m3-state-layer" id="feed-light" aria-pressed="false"><span class="m3-chip__label">Light #FFFFFF</span></button>
          </div>
        </div>
        <div class="feed-stage" id="feed-stage">
          <div class="feed-grid feed-yt" id="feed-grid"></div>
        </div>
      </section>

      <!-- PANEL 3: LEADERBOARD & SWAP-DUEL MATRIX -->
      <section id="panel-matrix" class="m3-tabs__panel" role="tabpanel" aria-labelledby="tab-matrix" hidden>
        <article class="m3-card m3-card--elevated pad" style="margin-bottom:14px;">
          <div class="card-title"><span>Ranked Cover Leaderboard (click any header to sort)</span></div>
          <div class="m3-table-container m3-table-container--sticky" tabindex="0" role="region" aria-label="Cover leaderboard">
            <table class="m3-table m3-table--sticky-header" data-m3-table id="thumbs-table">
              <thead>
                <tr>
                  <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number" aria-sort="ascending"><button type="button" class="m3-table__sort-btn">#</button></th>
                  <th scope="col" data-m3-sort data-type="text"><button type="button" class="m3-table__sort-btn">Verdict</button></th>
                  <th scope="col">Cover &amp; Aspect</th>
                  <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">Final</button></th>
                  <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">BT Win %</button></th>
                  <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">Clarity</button></th>
                  <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">Clutter</button></th>
                  <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">Mob OCR %</button></th>
                  <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">UI Coll %</button></th>
                  <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">Crop Loss %</button></th>
                  <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">Clickbait</button></th>
                  <th scope="col" class="m3-table__cell--numeric" data-m3-sort data-type="number"><button type="button" class="m3-table__sort-btn">Pop-Out %</button></th>
                </tr>
              </thead>
              <tbody id="thumbs-tbody"></tbody>
            </table>
          </div>
        </article>
        <article class="m3-card m3-card--elevated pad">
          <div class="card-title"><span>Head-to-Head Swap-Consistency Matrix (click a cell for duel rationale)</span></div>
          <div style="overflow-x:auto;" id="duel-matrix"></div>
          <div id="duel-detail">Click any cell in the matrix above to inspect the position-debiased duel note and Canva/Photoshop fix.</div>
        </article>
      </section>
    </div>
  </div>
</main>

<div id="appearance-sheet" class="m3-sheet m3-sheet--side m3-sheet--trailing" role="dialog" aria-modal="true" aria-labelledby="sheet-title" hidden>
  <div class="m3-sheet__scrim" aria-hidden="true"></div>
  <div class="m3-sheet__panel">
    <div class="m3-sheet__header">
      <h2 id="sheet-title" class="m3-sheet__title">Appearance</h2>
      <button type="button" class="m3-sheet__close" aria-label="Close" data-m3-sheet-close>✕</button>
    </div>
    <div class="m3-sheet__body">
      <section class="m3-theme-controller" data-m3-theme-controller aria-label="Theme and motion settings"></section>
    </div>
  </div>
</div>

<script id="thumb-payload" type="application/json">__PAYLOAD_JSON__</script>
<script src="https://m3x.umer.ai/cdn/v1/m3x.min.js"></script>
<script>
(() => {
  'use strict';
  const DATA = JSON.parse(document.getElementById('thumb-payload').textContent || '{}');
  const THUMBS = DATA.thumbnails || [];
  const SURFACES = DATA.surfaces || {};
  const COMPETITORS = DATA.competitors || [];
  const TOURN = DATA.tournament || {};

  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }
  function num(v, d = 0) { const n = Number(v); return Number.isFinite(n) ? n : d; }

  if (window.M3X) {
    try { window.M3X.initTheme(); window.M3X.init(); } catch (_e) {}
  }

  let activeIdx = 0;
  let activeTab = 'lab';
  let hudSurface = DATA.surface_key || 'AUTO_UNIVERSAL';
  let squintOn = false;
  let bgMode = 'dark';
  let showHud = true;
  let showOcr = true;
  let heatOpacity = 0.55;
  let lastNonZeroHeat = 0.55;
  let feedLayout = 'yt';
  let feedDark = true;
  const salCache = new Map();

  // Turbo-Alpha 256-entry RGB LUT
  const TURBO = (() => {
    const stops = [
      [0.0, [48, 18, 59]], [0.25, [40, 188, 235]], [0.5, [164, 252, 60]],
      [0.75, [251, 126, 33]], [1.0, [122, 4, 3]],
    ];
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let s0 = stops[0], s1 = stops[stops.length - 1];
      for (let k = 0; k < stops.length - 1; k++) {
        if (t >= stops[k][0] && t <= stops[k + 1][0]) { s0 = stops[k]; s1 = stops[k + 1]; break; }
      }
      const f = (t - s0[0]) / Math.max(1e-6, s1[0] - s0[0]);
      lut[i * 3] = Math.round(s0[1][0] + (s1[1][0] - s0[1][0]) * f);
      lut[i * 3 + 1] = Math.round(s0[1][1] + (s1[1][1] - s0[1][1]) * f);
      lut[i * 3 + 2] = Math.round(s0[1][2] + (s1[1][2] - s0[1][2]) * f);
    }
    return lut;
  })();

  async function decodeSal(idx) {
    if (salCache.has(idx)) return salCache.get(idx);
    const t = THUMBS[idx];
    const sp = t && t.saliency_pack;
    if (!sp || !sp.saliency_grid_b64 || typeof DecompressionStream === 'undefined') return null;
    try {
      const bin = atob(sp.saliency_grid_b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const ds = new DecompressionStream('deflate');
      const writer = ds.writable.getWriter();
      writer.write(bytes); writer.close();
      const buf = new Uint8Array(await new Response(ds.readable).arrayBuffer());
      const out = { w: num(sp.saliency_w, 32), h: num(sp.saliency_h, 32), data: buf };
      salCache.set(idx, out);
      return out;
    } catch (_e) { return null; }
  }

  function surfaceLabel(k) { return (SURFACES[k] && SURFACES[k].short_label) || k; }

  // Header & Surface dropdown
  document.getElementById('header-surface-badge').textContent = surfaceLabel(hudSurface);
  const hudSel = document.getElementById('hud-surface');
  hudSel.innerHTML = Object.keys(SURFACES).map(k =>
    `<option value="${esc(k)}">${esc(SURFACES[k].label || k)}</option>`
  ).join('');
  hudSel.value = hudSurface;

  function renderExecStrip() {
    if (!THUMBS.length) {
      document.getElementById('thumb-winner').innerHTML = '<div class="submeta">No covers loaded.</div>';
      return;
    }
    const w = THUMBS[0];
    const shortlist = THUMBS.slice(0, Math.min(3, THUMBS.length));
    document.getElementById('thumb-winner').innerHTML =
      `<div class="winner-pill">🏆 #1 WINNER · ${esc(w.filename)}</div>` +
      `<div class="submeta">${esc(w.aspect_label)} (${num(w.width)}×${num(w.height)}) · Score <strong class="mono">${num(w.final_score).toFixed(1)}</strong>/100 · Surface: <strong>${esc(DATA.surface_label || DATA.surface_key)}</strong></div>` +
      `<div class="shortlist-row">${shortlist.map((c, idx) =>
        `<button type="button" class="sl-chip" data-pick="${idx}">#${idx + 1} ${esc(c.filename)} (${num(c.final_score).toFixed(1)})</button>`
      ).join('')}</div>`;
    document.querySelectorAll('#thumb-winner [data-pick]').forEach(b =>
      b.addEventListener('click', e => selectCover(parseInt(e.currentTarget.dataset.pick, 10)))
    );

    const gamma = num(TOURN.position_bias_gamma, 0);
    const swapPct = num(TOURN.swap_consistency_pct, 100);
    const popTxt = num(DATA.competitor_count) > 0 ? `${num(DATA.competitor_count)} rivals` : 'Standalone';
    document.getElementById('thumb-tournament-meta').innerHTML =
      `<div class="meta-grid">` +
      `<div class="meta-tile"><div class="k">Swap Consistency</div><div class="v mono">${DATA.vlm_used ? swapPct.toFixed(0) + '%' : 'N/A'}</div></div>` +
      `<div class="meta-tile"><div class="k">VLM Pos Bias (γ)</div><div class="v mono">${DATA.vlm_used ? (gamma >= 0 ? '+' : '') + gamma.toFixed(2) : '—'}</div></div>` +
      `<div class="meta-tile"><div class="k">Saliency Engine</div><div class="v" style="font-size:12px;">${esc(String(DATA.saliency_backend || 'fft_lab_cpu').replace(/_/g, ' '))}</div></div>` +
      `<div class="meta-tile"><div class="k">Feed Pop-Out</div><div class="v" style="font-size:12px;">${esc(popTxt)}</div></div>` +
      `</div><div class="submeta">${DATA.vlm_used ? esc(TOURN.position_bias_label || '') + ' · ' + num(TOURN.duel_count) + ' visual duels' : 'Physics-only mode (add DEEPSEEK_API_KEY for swap-tested VLM duels)'}</div>`;
  }

  function renderVariantStrip() {
    const strip = document.getElementById('variant-strip');
    strip.innerHTML = THUMBS.map((t, i) =>
      `<button type="button" class="v-card${i === activeIdx ? ' active' : ''}" data-idx="${i}">` +
      `<div class="v-thumb-box"><img src="${esc(t.preview_data_url || '')}" alt="${esc(t.filename)}"></div>` +
      `<div class="v-name">#${num(t.rank)} ${esc(t.filename)}</div>` +
      `<div class="v-sub"><span class="mono">${esc(t.aspect_label)}</span><span class="mono"><strong>${num(t.final_score).toFixed(1)}</strong></span></div>` +
      `</button>`
    ).join('');
    strip.querySelectorAll('[data-idx]').forEach(el =>
      el.addEventListener('click', e => selectCover(parseInt(e.currentTarget.dataset.idx, 10)))
    );
  }

  function computeSecondaryCrop(w, h, sk) {
    const spec = SURFACES[sk] || {};
    if (Array.isArray(spec.secondary_crop_norm)) return spec.secondary_crop_norm;
    const ratio = w / Math.max(1, h);
    if (sk === 'WEB_ARTICLE_OG_DISCOVER') {
      if (ratio > 1) { const hw = (h / Math.max(1, w)) * 0.5; return [Math.max(0, 0.5 - hw), 0, Math.min(1, 0.5 + hw), 1]; }
      const hh = (w / Math.max(1, h)) * 0.5; return [0, Math.max(0, 0.5 - hh), 1, Math.min(1, 0.5 + hh)];
    }
    if (h > w * 1.05) {
      const tr = 0.75;
      if (ratio < tr) { const vh = (w / tr) / Math.max(1, h); const p = Math.max(0, (1 - vh) * 0.5); return [0, p, 1, 1 - p]; }
      const vw = (h * tr) / Math.max(1, w); const p = Math.max(0, (1 - vw) * 0.5); return [p, 0, 1 - p, 1];
    }
    if (ratio > 1) { const vw = h / Math.max(1, w); const p = Math.max(0, (1 - vw) * 0.5); return [p, 0, 1 - p, 1]; }
    return [0.05, 0.05, 0.95, 0.95];
  }

  async function drawOverlays() {
    const t = THUMBS[activeIdx];
    if (!t) return;
    const img = document.getElementById('stage-img');
    const heatC = document.getElementById('stage-heat');
    const hudC = document.getElementById('stage-hud');
    const rect = img.getBoundingClientRect();
    const dw = Math.max(1, Math.round(rect.width || num(t.width, 320)));
    const dh = Math.max(1, Math.round(rect.height || num(t.height, 180)));

    heatC.width = dw; heatC.height = dh;
    const hctx = heatC.getContext('2d');
    hctx.clearRect(0, 0, dw, dh);
    if (heatOpacity > 0.01) {
      const sal = await decodeSal(activeIdx);
      if (sal && sal.data.length >= sal.w * sal.h) {
        const off = document.createElement('canvas');
        off.width = sal.w; off.height = sal.h;
        const octx = off.getContext('2d');
        const idata = octx.createImageData(sal.w, sal.h);
        for (let i = 0; i < sal.w * sal.h; i++) {
          const v = sal.data[i];
          idata.data[i * 4] = TURBO[v * 3];
          idata.data[i * 4 + 1] = TURBO[v * 3 + 1];
          idata.data[i * 4 + 2] = TURBO[v * 3 + 2];
          idata.data[i * 4 + 3] = Math.round(Math.pow(v / 255, 0.85) * 235 * heatOpacity);
        }
        octx.putImageData(idata, 0, 0);
        hctx.imageSmoothingEnabled = true;
        hctx.drawImage(off, 0, 0, dw, dh);
      }
    }

    hudC.width = dw; hudC.height = dh;
    const ctx = hudC.getContext('2d');
    ctx.clearRect(0, 0, dw, dh);
    const spec = SURFACES[hudSurface] || {};

    if (showHud) {
      // Secondary crop frame
      const crop = computeSecondaryCrop(num(t.width, 1), num(t.height, 1), hudSurface);
      ctx.save();
      ctx.strokeStyle = 'rgba(16,185,129,0.92)';
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(crop[0] * dw, crop[1] * dh, (crop[2] - crop[0]) * dw, (crop[3] - crop[1]) * dh);
      ctx.restore();

      // Caution masks (amber)
      (spec.caution_masks || []).forEach(m => {
        const [x0, y0, x1, y1] = m.norm;
        ctx.fillStyle = 'rgba(245,158,11,0.22)';
        ctx.strokeStyle = 'rgba(245,158,11,0.85)';
        ctx.lineWidth = 1;
        ctx.fillRect(x0 * dw, y0 * dh, (x1 - x0) * dw, (y1 - y0) * dh);
        ctx.strokeRect(x0 * dw, y0 * dh, (x1 - x0) * dw, (y1 - y0) * dh);
      });
      // Hard masks (crimson)
      (spec.hard_masks || []).forEach(m => {
        const [x0, y0, x1, y1] = m.norm;
        ctx.fillStyle = 'rgba(239,68,68,0.34)';
        ctx.strokeStyle = 'rgba(239,68,68,0.95)';
        ctx.lineWidth = 1.5;
        ctx.fillRect(x0 * dw, y0 * dh, (x1 - x0) * dw, (y1 - y0) * dh);
        ctx.strokeRect(x0 * dw, y0 * dh, (x1 - x0) * dw, (y1 - y0) * dh);
        if (dw > 220) {
          ctx.fillStyle = '#FFFFFF';
          ctx.font = 'bold 10px ui-monospace,monospace';
          ctx.fillText(m.label || m.id, x0 * dw + 4, Math.min(dh - 4, y0 * dh + 12));
        }
      });
    }

    if (showOcr && Array.isArray(t.ocr_boxes_norm)) {
      ctx.save();
      ctx.strokeStyle = '#06B6D4';
      ctx.fillStyle = 'rgba(6,182,212,0.14)';
      ctx.lineWidth = 2;
      t.ocr_boxes_norm.forEach(b => {
        const [x0, y0, x1, y1] = b;
        ctx.fillRect(x0 * dw, y0 * dh, (x1 - x0) * dw, (y1 - y0) * dh);
        ctx.strokeRect(x0 * dw, y0 * dh, (x1 - x0) * dw, (y1 - y0) * dh);
      });
      ctx.restore();
    }
  }

  function barColor(val) {
    if (val >= 70) return '#10B981';
    if (val >= 45) return '#F59E0B';
    return '#EF4444';
  }

  function renderDiagnostics() {
    const t = THUMBS[activeIdx];
    if (!t) return;
    document.getElementById('stage-label').textContent = `#${num(t.rank)} ${t.filename}`;
    document.getElementById('stage-dims').textContent = `${num(t.width)}×${num(t.height)} · ${t.aspect_label} (${t.orientation})`;
    document.getElementById('active-cover-score').textContent = `${num(t.final_score).toFixed(1)} / 100`;
    document.getElementById('physics-total').textContent = `Physics ${num(t.physics_score).toFixed(1)}`;

    const img = document.getElementById('stage-img');
    const wrap = document.getElementById('stage-wrap');
    const spec = SURFACES[hudSurface] || {};
    wrap.classList.toggle('squint-on', squintOn);
    wrap.style.width = squintOn ? `${num(spec.mobile_squint_w, 168)}px` : '100%';
    document.getElementById('stage-bg').classList.toggle('light-mode', bgMode === 'light');
    img.onload = () => drawOverlays();
    img.src = t.preview_data_url || '';
    if (img.complete) drawOverlays();

    const clutterVal = Math.max(0, 100 - num(t.visual_clutter_score, 50));
    const safetyVal = Math.max(0, 100 - (num(t.ui_hard_collision_pct) * 1.4 + num(t.ui_ocr_collision_pct) * 1.4 + num(t.cross_crop_loss_pct) * 0.6));
    const metrics = [
      ['200ms Focal Clarity', num(t.focal_clarity), `${num(t.focal_clarity).toFixed(0)}`],
      ['Anti-Clutter (lower raw)', clutterVal, `${num(t.visual_clutter_score).toFixed(0)}r`],
      ['Mobile Squint Structure', num(t.mobile_squint_pct), `${num(t.mobile_squint_pct).toFixed(0)}%`],
      ['Mobile OCR Legibility', num(t.mobile_ocr_survival_pct, 100), t.ocr_available ? `${num(t.mobile_ocr_survival_pct).toFixed(0)}%` : 'N/A'],
      ['Dual-Mode Edge Survival', num(t.dual_mode_survival_score), `${num(t.dual_mode_survival_score).toFixed(0)}`],
      ['UI & Cross-Crop Safety', safetyVal, `${safetyVal.toFixed(0)}`],
    ];
    if (t.clickbait_risk_mean != null) {
      const integ = Math.max(0, 100 - num(t.clickbait_risk_mean));
      metrics.push(['Click-Promise Integrity', integ, `${integ.toFixed(0)}`]);
    }
    if (t.competitor_mode && t.feed_saliency_share_pct != null) {
      const pop = Math.min(100, num(t.feed_saliency_share_pct) * 3.0);
      metrics.push(['Feed Pop-Out vs Rivals', pop, `${num(t.feed_saliency_share_pct).toFixed(1)}%`]);
    }
    document.getElementById('physics-bars').innerHTML = metrics.map(([lbl, v, txt]) =>
      `<div class="p-row"><span>${esc(lbl)}</span><div class="p-track"><div class="p-fill" style="width:${Math.max(2, Math.min(100, v))}%;background:${barColor(v)}"></div></div><span class="mono" style="text-align:right">${esc(txt)}</span></div>`
    ).join('');

    const warns = (t.compliance_warnings || []).map(w => `<div style="color:var(--amber);margin-top:4px;">⚠ ${esc(w)}</div>`).join('');
    const titleLine = DATA.headline_or_title ? `<div><strong>Title / Headline:</strong> ${esc(DATA.headline_or_title)}</div>` : '';
    const ocrLine = t.ocr_available
      ? `<div><strong>OCR (${num(t.ocr_word_count)} words):</strong> ${esc(t.ocr_text || '(no text)')} · Title Redundancy: <strong class="mono">${num(t.title_redundancy_pct).toFixed(0)}%</strong></div>`
      : `<div style="color:var(--dim)">RapidOCR not installed in this environment (install rapidocr on Colab for dual-scale mobile OCR).</div>`;
    const faceLine = `<div><strong>Focal Peaks:</strong> ${num(t.focal_peak_count)} (ideal ≤3) · <strong>Faces:</strong> ${num(t.face_count)} (${num(t.face_area_pct).toFixed(1)}% area) · <strong>Scanpath:</strong> ${esc(t.scanpath_pattern || '')}</div>`;
    const sigLine = t.siglip2_title_align != null ? `<div><strong>SigLIP 2 Title–Image Align:</strong> <span class="mono">${num(t.siglip2_title_align).toFixed(3)}</span></div>` : '';
    document.getElementById('complementarity-box').innerHTML = titleLine + ocrLine + faceLine + sigLine + warns;

    const fixes = t.surgical_fixes || [];
    const fixesHtml = fixes.length
      ? fixes.map(f => `<div class="fix-mini"><span class="sev-${esc(f.severity)}">${esc(f.severity)}</span><span>${esc(f.fix)}</span></div>`).join('')
      : `<div class="submeta" style="color:var(--emerald)">No major physics issues detected!</div>`;
    document.getElementById('thumb-top-fixes').innerHTML = fixes.slice(0, 3).length
      ? fixes.slice(0, 3).map(f => `<div class="fix-mini"><span class="sev-${esc(f.severity)}">${esc(f.severity)}</span><span>${esc(f.fix)}</span></div>`).join('')
      : `<div class="submeta" style="color:var(--emerald)">Clean pre-attentive profile — ready for live A/B split test!</div>`;
    const wins = (t.vlm_winning_elements || []).map(w => `<div class="fix-mini" style="border-color:rgba(16,185,129,0.4)"><span style="color:var(--emerald);font-weight:800;font-size:10px">WIN</span><span>${esc(w)}</span></div>`).join('');
    document.getElementById('fixes-list').innerHTML = wins + fixesHtml;
  }

  function renderFeedSimulator() {
    const stage = document.getElementById('feed-stage');
    const grid = document.getElementById('feed-grid');
    stage.classList.toggle('light-mode', !feedDark);
    grid.className = 'feed-grid feed-' + feedLayout;
    const title = DATA.headline_or_title || 'Why 90% of Visual Covers Lose Scroll-Stop in 200ms';

    const items = [];
    const maxLen = Math.max(THUMBS.length, COMPETITORS.length);
    for (let i = 0; i < maxLen; i++) {
      if (i < THUMBS.length) items.push({ kind: 'cand', data: THUMBS[i] });
      if (i < COMPETITORS.length) items.push({ kind: 'comp', data: COMPETITORS[i] });
    }
    grid.innerHTML = items.map(it => {
      if (it.kind === 'comp') {
        const c = it.data;
        const asp = feedLayout === 'grid34' ? 'aspect-ratio:3/4;' : feedLayout === 'og' ? 'aspect-ratio:1.91/1;' : feedLayout === 'pin' ? 'aspect-ratio:2/3;' : 'aspect-ratio:16/9;';
        return `<div class="feed-card"><div class="feed-media" style="${asp}"><img src="${esc(c.data_url)}" alt="${esc(c.filename)}"><span class="feed-tag comp">RIVAL</span></div>` +
          (feedLayout === 'grid34' ? '' : `<div class="feed-meta"><div class="feed-title">${esc(c.filename)}</div><div class="feed-sub">Competitor baseline</div></div>`) + `</div>`;
      }
      const t = it.data;
      const asp = feedLayout === 'grid34' ? 'aspect-ratio:3/4;' : feedLayout === 'og' ? 'aspect-ratio:1.91/1;' : feedLayout === 'pin' ? `aspect-ratio:${Math.max(0.55, num(t.width, 2) / Math.max(1, num(t.height, 3))).toFixed(3)};` : (feedLayout === 'yt' || feedLayout === 'mob') ? `aspect-ratio:${num(t.width, 16) >= num(t.height, 9) ? '16/9' : Math.max(0.56, num(t.width, 9) / Math.max(1, num(t.height, 16))).toFixed(3)};` : '';
      const badge = feedLayout === 'grid34' ? '' : `<span class="feed-badge">${feedLayout === 'og' ? 'ARTICLE' : '12:34'}</span>`;
      return `<div class="feed-card is-cand"><div class="feed-media" style="${asp}"><img src="${esc(t.preview_data_url || '')}" alt="${esc(t.filename)}"><span class="feed-tag">#${num(t.rank)} · ${num(t.final_score).toFixed(0)}</span>${badge}</div>` +
        (feedLayout === 'grid34' ? '' : `<div class="feed-meta"><div class="feed-title">${esc(title)}</div><div class="feed-sub">${esc(t.filename)} · ${esc(t.aspect_label)}</div></div>`) + `</div>`;
    }).join('');
  }

  function renderMatrixTab() {
    const tbody = document.getElementById('thumbs-tbody');
    tbody.innerHTML = THUMBS.map(t => {
      const v = String(t.verdict || 'FIX_BEFORE_PUBLISH');
      const btV = t.bt_win_prob_vs_avg == null ? -1 : num(t.bt_win_prob_vs_avg);
      const cbV = t.clickbait_risk_mean == null ? -1 : num(t.clickbait_risk_mean);
      const popV = t.feed_saliency_share_pct == null ? -1 : num(t.feed_saliency_share_pct);
      return `<tr>` +
        `<td class="m3-table__cell--numeric mono" data-value="${num(t.rank)}">${num(t.rank)}</td>` +
        `<td data-value="${esc(v)}"><span class="verdict-pill v-${esc(v)}">${esc(v)}</span></td>` +
        `<td><strong>${esc(t.filename)}</strong><br><span class="submeta mono">${esc(t.aspect_label)} · ${num(t.width)}×${num(t.height)}</span></td>` +
        `<td class="m3-table__cell--numeric mono" data-value="${num(t.final_score).toFixed(1)}"><strong>${num(t.final_score).toFixed(1)}</strong></td>` +
        `<td class="m3-table__cell--numeric mono" data-value="${btV.toFixed(1)}">${btV < 0 ? '—' : btV.toFixed(1) + '%'}</td>` +
        `<td class="m3-table__cell--numeric mono" data-value="${num(t.focal_clarity).toFixed(1)}">${num(t.focal_clarity).toFixed(0)}</td>` +
        `<td class="m3-table__cell--numeric mono" data-value="${num(t.visual_clutter_score).toFixed(1)}">${num(t.visual_clutter_score).toFixed(0)}</td>` +
        `<td class="m3-table__cell--numeric mono" data-value="${num(t.mobile_ocr_survival_pct, 100).toFixed(1)}">${t.ocr_available ? num(t.mobile_ocr_survival_pct).toFixed(0) + '%' : '—'}</td>` +
        `<td class="m3-table__cell--numeric mono" data-value="${num(t.ui_hard_collision_pct).toFixed(1)}">${num(t.ui_hard_collision_pct).toFixed(1)}%</td>` +
        `<td class="m3-table__cell--numeric mono" data-value="${num(t.cross_crop_loss_pct).toFixed(1)}">${num(t.cross_crop_loss_pct).toFixed(1)}%</td>` +
        `<td class="m3-table__cell--numeric mono" data-value="${cbV.toFixed(1)}">${cbV < 0 ? '—' : cbV.toFixed(0)}</td>` +
        `<td class="m3-table__cell--numeric mono" data-value="${popV.toFixed(1)}">${popV < 0 ? '—' : popV.toFixed(1) + '%'}</td>` +
        `</tr>`;
    }).join('');

    const mx = TOURN.pairwise_matrix || [];
    const host = document.getElementById('duel-matrix');
    if (!mx.length) {
      host.innerHTML = '<div class="submeta">No head-to-head swap duels recorded.</div>';
      return;
    }
    const head = `<tr><th>Row vs Col</th>${THUMBS.map(t => `<th>#${num(t.rank)} ${esc(t.filename.slice(0, 14))}</th>`).join('')}</tr>`;
    const rows = mx.map((row, ri) =>
      `<tr><th style="text-align:left">#${num(THUMBS[ri].rank)} ${esc(THUMBS[ri].filename.slice(0, 16))}</th>` +
      row.map((cell, ci) =>
        `<td class="mx-cell mx-${esc(cell.status)}" data-ri="${ri}" data-ci="${ci}">${esc(cell.score)}</td>`
      ).join('') + `</tr>`
    ).join('');
    host.innerHTML = `<table class="mx-table"><thead>${head}</thead><tbody>${rows}</tbody></table>`;
    host.querySelectorAll('.mx-cell').forEach(td => td.addEventListener('click', e => {
      const ri = parseInt(e.currentTarget.dataset.ri, 10);
      const ci = parseInt(e.currentTarget.dataset.ci, 10);
      const c = mx[ri][ci];
      if (ri === ci) { document.getElementById('duel-detail').textContent = 'Self comparison.'; return; }
      document.getElementById('duel-detail').innerHTML =
        `<strong>${esc(THUMBS[ri].filename)}</strong> vs <strong>${esc(THUMBS[ci].filename)}</strong> → <span class="mono">${esc(c.score)}</span><br>` +
        `<span><strong>Winning edge:</strong> ${esc(c.note || 'No note recorded')}</span><br>` +
        `<span><strong>Loser fix:</strong> ${esc(c.fix || 'No fix recorded')}</span>`;
    }));
  }

  function selectCover(idx) {
    if (!THUMBS.length) return;
    activeIdx = (idx + THUMBS.length) % THUMBS.length;
    renderVariantStrip();
    renderDiagnostics();
  }

  function switchTab(tabKey) {
    activeTab = tabKey;
    const tabs = Array.from(document.querySelectorAll('#thumb-tabs [data-tab]'));
    tabs.forEach(btn => {
      const on = btn.dataset.tab === tabKey;
      btn.classList.toggle('is-active', on);
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-selected', on ? 'true' : 'false');
      btn.tabIndex = on ? 0 : -1;
    });
    ['lab', 'feed', 'matrix'].forEach(k => {
      const panel = document.getElementById('panel-' + k);
      if (panel) panel.hidden = (k !== tabKey);
    });
    if (tabKey === 'lab') drawOverlays();
    if (tabKey === 'feed') renderFeedSimulator();
  }

  // M3X Tabs event + click fallback
  const tabHost = document.getElementById('thumb-tabs');
  tabHost.addEventListener('m3:tabs-change', e => {
    const key = e.detail && e.detail.tab && e.detail.tab.dataset ? e.detail.tab.dataset.tab : null;
    if (key) switchTab(key);
  });
  tabHost.querySelectorAll('[data-tab]').forEach(btn =>
    btn.addEventListener('click', e => switchTab(e.currentTarget.dataset.tab))
  );

  // Controls
  hudSel.addEventListener('change', e => {
    hudSurface = e.target.value;
    document.getElementById('header-surface-badge').textContent = surfaceLabel(hudSurface);
    renderDiagnostics();
  });
  function syncChip(id, on) {
    const el = document.getElementById(id);
    el.classList.toggle('is-selected', on);
    el.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  document.getElementById('chip-squint').addEventListener('click', () => {
    squintOn = !squintOn; syncChip('chip-squint', squintOn); renderDiagnostics();
  });
  document.getElementById('chip-bg-dark').addEventListener('click', () => {
    bgMode = 'dark'; syncChip('chip-bg-dark', true); syncChip('chip-bg-light', false);
    document.getElementById('stage-bg').classList.remove('light-mode');
  });
  document.getElementById('chip-bg-light').addEventListener('click', () => {
    bgMode = 'light'; syncChip('chip-bg-dark', false); syncChip('chip-bg-light', true);
    document.getElementById('stage-bg').classList.add('light-mode');
  });
  document.getElementById('chip-hud').addEventListener('click', () => {
    showHud = !showHud; syncChip('chip-hud', showHud); drawOverlays();
  });
  document.getElementById('chip-ocr').addEventListener('click', () => {
    showOcr = !showOcr; syncChip('chip-ocr', showOcr); drawOverlays();
  });
  const heatInput = document.getElementById('heat-opacity');
  heatInput.addEventListener('input', e => {
    const v = Math.max(0, Math.min(100, parseInt(e.target.value || '0', 10)));
    heatOpacity = v / 100;
    if (heatOpacity > 0.01) lastNonZeroHeat = heatOpacity;
    document.getElementById('heat-pct').textContent = v + '%';
    drawOverlays();
  });

  // Feed controls
  document.querySelectorAll('#feed-layout-chips [data-layout]').forEach(btn =>
    btn.addEventListener('click', e => {
      feedLayout = e.currentTarget.dataset.layout;
      document.querySelectorAll('#feed-layout-chips [data-layout]').forEach(b => {
        const on = b === e.currentTarget;
        b.classList.toggle('is-selected', on);
        b.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      renderFeedSimulator();
    })
  );
  document.getElementById('feed-dark').addEventListener('click', () => {
    feedDark = true; syncChip('feed-dark', true); syncChip('feed-light', false); renderFeedSimulator();
  });
  document.getElementById('feed-light').addEventListener('click', () => {
    feedDark = false; syncChip('feed-dark', false); syncChip('feed-light', true); renderFeedSimulator();
  });

  // Export Markdown Fix Cut-List
  document.getElementById('btn-export-md').addEventListener('click', () => {
    const lines = [
      `# NeuroLab Visual Cover & Thumbnail Cut-List`,
      `- **Surface:** ${DATA.surface_label || DATA.surface_key}`,
      `- **Niche:** ${DATA.niche || ''}`,
      `- **Title / Headline:** ${DATA.headline_or_title || '(none)'}`,
      `- **Swap Consistency:** ${DATA.vlm_used ? num(TOURN.swap_consistency_pct).toFixed(1) + '%' : 'N/A (physics only)'} · **VLM Position Bias γ:** ${num(TOURN.position_bias_gamma).toFixed(3)}`,
      ``,
    ];
    THUMBS.forEach(t => {
      lines.push(`## #${num(t.rank)} ${t.filename} — ${num(t.final_score).toFixed(1)}/100 (${t.verdict})`);
      lines.push(`- Dimensions: ${num(t.width)}×${num(t.height)} (${t.aspect_label}) · Clarity: ${num(t.focal_clarity).toFixed(0)} · Clutter: ${num(t.visual_clutter_score).toFixed(0)} · UI Coll: ${num(t.ui_hard_collision_pct).toFixed(1)}% · Crop Loss: ${num(t.cross_crop_loss_pct).toFixed(1)}%`);
      (t.surgical_fixes || []).forEach(f => lines.push(`- **[${f.severity}]** ${f.fix}`));
      lines.push(``);
    });
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'thumbnail_fix_cutlist.md';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    if (window.M3X && typeof window.M3X.toast === 'function') {
      try { window.M3X.toast('Exported thumbnail_fix_cutlist.md', { tone: 'success' }); } catch (_e) {}
    }
  });

  // Keyboard Shortcuts
  window.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    if (e.key === 'h' || e.key === 'H') {
      heatOpacity = heatOpacity > 0.01 ? 0 : (lastNonZeroHeat || 0.55);
      const pct = Math.round(heatOpacity * 100);
      heatInput.value = String(pct);
      document.getElementById('heat-pct').textContent = pct + '%';
      const sw = document.getElementById('heat-slider-wrap');
      if (window.M3X && sw) { try { window.M3X.getInstance(sw, 'slider')?.setValue(pct); } catch (_e) {} }
      drawOverlays();
    } else if (e.key === 'u' || e.key === 'U') {
      document.getElementById('chip-hud').click();
    } else if (e.key === 'o' || e.key === 'O') {
      document.getElementById('chip-ocr').click();
    } else if (e.key === 'm' || e.key === 'M') {
      document.getElementById('chip-squint').click();
    } else if (e.key === 'ArrowRight') {
      selectCover(activeIdx + 1);
    } else if (e.key === 'ArrowLeft') {
      selectCover(activeIdx - 1);
    } else if (e.key === '1') switchTab('lab');
    else if (e.key === '2') switchTab('feed');
    else if (e.key === '3') switchTab('matrix');
  });

  window.addEventListener('resize', () => { if (activeTab === 'lab') drawOverlays(); });

  // Init
  renderExecStrip();
  renderVariantStrip();
  renderDiagnostics();
  renderFeedSimulator();
  renderMatrixTab();
})();
</script>
</body>
</html>
"""


def build_thumbnails_html(
    report: Dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Builds a self-contained offline M3X Universal Visual Cover & Thumbnail Lab HTML report."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = _THUMBNAILS_TEMPLATE.replace("__PAYLOAD_JSON__", _safe_json_for_script(report))
    out_path.write_text(doc, encoding="utf-8")
    return out_path
