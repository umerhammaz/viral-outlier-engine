"""Same-Creator Matched-Pair Contrastive Ranker (Bradley-Terry Delta-Phi Engine).

Eliminates creator/follower/lighting/algorithm survivorship confounds algebraically by
modeling within-creator matched pairs (10x Outlier vs 0.5x Control Flop), validated via
strict Leave-One-Creator-Out CV (or clearly flagged SINGLE_CREATOR_INTERNAL_CV fallback)
+ exact deterministic 2^(n-1) sign-flip permutation p-values for small N.
"""

from __future__ import annotations

import inspect
import itertools
import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

# Exact 22-feature orthogonal contract aligned 1:1 with signals.py + cognitive.py.
FEATURE_COLS: List[str] = [
    # Vision / JEPA / Saliency / Audio-Pacing (10)
    "hook_3s_jepa_surprise",
    "hook_3s_signal_to_spam",
    "overall_signal_to_spam",
    "hook_3s_clarity_score",
    "overall_ui_hard_collision_pct",
    "overall_tension_sweet_spot",
    "cuts_per_10s",
    "dead_air_ratio",
    "peak_reading_load_wpm",
    "vocal_pitch_std_mean",
    # Narrative Surprisal (3)
    "hook_surprisal_mean_0_3s",
    "surprisal_entropy_rate_bps",
    "payoff_surprisal_spike_last15",
    # Curiosity Debt & Re-Contextualization Loop (5)
    "mean_curiosity_debt",
    "zero_exit_ramp_ratio",
    "staggered_handoff_score",
    "log_payoff_compression_ratio",
    "recontextualization_loop_score",
    # 12-Persona Tail Variance (4)
    "tail_dm_send_rate",
    "polarization_arousal_std",
    "p25_survival_ratio",
    "comment_loop_bait_score",
]

_SPEECH_ONLY_COLS = {
    "overall_tension_sweet_spot",
    "vocal_pitch_std_mean",
    "hook_surprisal_mean_0_3s",
    "surprisal_entropy_rate_bps",
    "payoff_surprisal_spike_last15",
    "mean_curiosity_debt",
    "zero_exit_ramp_ratio",
    "staggered_handoff_score",
    "log_payoff_compression_ratio",
    "recontextualization_loop_score",
    "tail_dm_send_rate",
    "polarization_arousal_std",
    "p25_survival_ratio",
    "comment_loop_bait_score",
}

_FEAT_TO_CAT: Dict[str, str] = {
    "zero_exit_ramp_ratio": "CURIOSITY_GAP",
    "overall_ui_hard_collision_pct": "UI_COLLISION",
    "hook_3s_signal_to_spam": "SENSORY_SPAM",
    "overall_signal_to_spam": "SENSORY_SPAM",
    "dead_air_ratio": "DEAD_AIR",
    "p25_survival_ratio": "EARLY_DROP",
}

EDIT_PLAYBOOK: Dict[str, str] = {
    "hook_3s_jepa_surprise": "Open with a conceptual visual twist (unexpected state change in 0-3s), not a static talking head.",
    "hook_3s_signal_to_spam": "Remove pointless zooms/flashes in 0-3s; keep frames calm while making the concept shift sharply.",
    "overall_signal_to_spam": "Replace chaotic B-roll/transitions with meaningful visual reveals that actually advance the idea.",
    "hook_3s_clarity_score": "De-clutter Frame 0 to ONE unmistakable focal point (face, object, or 3-word text) at mobile scale.",
    "overall_ui_hard_collision_pct": "Shift faces/captions inside the Universal safe box [X:120..888, Y:300..1248] clear of UI buttons.",
    "overall_tension_sweet_spot": "Avoid literal show-and-tell; make visuals slightly contradict or escalate the spoken line.",
    "cuts_per_10s": "Re-pace shot rhythm toward your niche's outlier median (avoid both static lectures and frantic 1s cuts).",
    "dead_air_ratio": "Tighten J/L cuts to remove silent gaps (>0.35s) with zero speech and low RMS energy.",
    "peak_reading_load_wpm": "Trim stacked on-screen captions so combined spoken + new OCR text stays readable (under 180-220 WPM).",
    "vocal_pitch_std_mean": "Break monotone delivery with sharper pitch contrast on hook and payoff words.",
    "hook_surprisal_mean_0_3s": "Cut cliche opening phrasing; front-load an unexpected, concrete high-surprisal claim in 0-3s.",
    "surprisal_entropy_rate_bps": "Compress filler words so every second carries higher genuine information density.",
    "payoff_surprisal_spike_last15": "Save your sharpest reversal, stat, or twist for the final 15% of runtime.",
    "mean_curiosity_debt": "Raise narrative stakes (money, status, irreversible mistake) and keep a major loop open throughout.",
    "zero_exit_ramp_ratio": "Inject a new staggered open loop BEFORE resolving the previous loop so debt never drops to 0 mid-video.",
    "staggered_handoff_score": "Open Loop B 2-4 seconds BEFORE closing Loop A (eliminate clean chapter boundaries).",
    "log_payoff_compression_ratio": "Delay resolving your main open question into the final 15% rather than leaking answers early.",
    "recontextualization_loop_score": "Delete dead outro phrases; rewrite final 3s to syntactically wrap into Frame 0 or reframe it.",
    "tail_dm_send_rate": "Embed one hyper-specific relatable mirror or contrarian insight someone forwards in 3-7 words.",
    "polarization_arousal_std": "Replace hedged 'safe' framing with a sharper, falsifiable angle that splits believers vs skeptics.",
    "p25_survival_ratio": "Fix the earliest persona bounce cliff with an immediate stakes escalation or pattern interrupt.",
    "comment_loop_bait_score": "Add one crisp, debatable assertion (or subtle visual detail) that invites comments while the clip loops.",
}

_HEURISTIC_WEIGHTS: Dict[str, Tuple[float, float, float]] = {
    "hook_3s_jepa_surprise": (0.8, 0.35, 0.20),
    "hook_3s_signal_to_spam": (1.1, 2.0, 1.2),
    "overall_signal_to_spam": (0.8, 1.8, 1.0),
    "hook_3s_clarity_score": (1.1, 65.0, 15.0),
    "overall_ui_hard_collision_pct": (-0.9, 12.0, 10.0),
    "overall_tension_sweet_spot": (0.7, 65.0, 20.0),
    "cuts_per_10s": (0.15, 3.0, 2.0),
    "dead_air_ratio": (-0.8, 0.08, 0.08),
    "peak_reading_load_wpm": (-0.5, 220.0, 70.0),
    "vocal_pitch_std_mean": (0.4, 30.0, 15.0),
    "hook_surprisal_mean_0_3s": (0.9, 7.5, 2.5),
    "surprisal_entropy_rate_bps": (0.5, 18.0, 7.0),
    "payoff_surprisal_spike_last15": (0.7, 1.15, 0.4),
    "mean_curiosity_debt": (0.8, 3.5, 2.0),
    "zero_exit_ramp_ratio": (-1.3, 0.15, 0.18),
    "staggered_handoff_score": (0.9, 0.55, 0.35),
    "log_payoff_compression_ratio": (0.7, 1.0, 0.6),
    "recontextualization_loop_score": (1.1, 45.0, 25.0),
    "tail_dm_send_rate": (1.5, 0.15, 0.15),
    "polarization_arousal_std": (0.9, 1.0, 0.45),
    "p25_survival_ratio": (0.9, 0.35, 0.25),
    "comment_loop_bait_score": (0.8, 35.0, 25.0),
}


def _safe_finite(val: Any, default: float = 0.0) -> float:
    try:
        if isinstance(val, str):
            val = val.replace(",", "").strip()
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def extract_feature_vector(telemetry: Dict[str, Any]) -> Dict[str, float]:
    """Maps a unified telemetry.json dict cleanly onto all 22 finite FEATURE_COLS."""
    kpi = telemetry.get("summary_kpis") or {}
    cog = telemetry.get("cognitive") or {}
    surp = cog.get("surprisal_features") or telemetry.get("surprisal_features") or {}
    debt = cog.get("curiosity_debt") or telemetry.get("curiosity_debt") or {}
    council = cog.get("persona_council") or telemetry.get("persona_council") or {}
    pol = council.get("polarization_variance") or {}
    meta = telemetry.get("video_metadata") or {}
    dur = max(1.0, _safe_finite(meta.get("duration_sec"), 30.0))

    p25_ratio = (council.get("features") or {}).get("p25_survival_ratio")
    if p25_ratio is None:
        p25_s = council.get("p25_early_drop_s")
        p25_ratio = (_safe_finite(p25_s) / dur) if p25_s is not None else 0.35

    raw = {
        "hook_3s_jepa_surprise": kpi.get("hook_3s_jepa_surprise_mean", 0.0),
        "hook_3s_signal_to_spam": kpi.get("hook_3s_signal_to_spam_mean", 0.0),
        "overall_signal_to_spam": kpi.get("overall_signal_to_spam_mean", 0.0),
        "hook_3s_clarity_score": kpi.get("hook_3s_clarity_mean", 50.0),
        "overall_ui_hard_collision_pct": kpi.get("overall_ui_hard_collision_mean_pct", 0.0),
        "overall_tension_sweet_spot": kpi.get("overall_tension_sweet_spot_mean", 50.0),
        "cuts_per_10s": kpi.get("cuts_per_10s", 0.0),
        "dead_air_ratio": kpi.get("dead_air_ratio", 0.0),
        "peak_reading_load_wpm": kpi.get("peak_reading_load_wpm", 0.0),
        "vocal_pitch_std_mean": kpi.get("vocal_pitch_std_mean", 0.0),
        "hook_surprisal_mean_0_3s": surp.get("hook_surprisal_mean_0_3s", 0.0),
        "surprisal_entropy_rate_bps": surp.get("surprisal_entropy_rate_bps", 0.0),
        "payoff_surprisal_spike_last15": surp.get("payoff_surprisal_spike_last15", 1.0),
        "mean_curiosity_debt": debt.get("mean_curiosity_debt", (debt.get("features") or {}).get("mean_curiosity_debt", 0.0)),
        "zero_exit_ramp_ratio": debt.get("zero_exit_ramp_ratio", (debt.get("features") or {}).get("zero_exit_ramp_ratio", 0.0)),
        "staggered_handoff_score": debt.get("staggered_handoff_score", (debt.get("features") or {}).get("staggered_handoff_score", 0.0)),
        "log_payoff_compression_ratio": debt.get("log_payoff_compression_ratio", (debt.get("features") or {}).get("log_payoff_compression_ratio", 0.0)),
        "recontextualization_loop_score": debt.get("recontextualization_loop_score", 0.0),
        "tail_dm_send_rate": council.get("tail_dm_send_rate", 0.0),
        "polarization_arousal_std": pol.get("arousal_std", (council.get("features") or {}).get("polarization_arousal_std", 0.0)),
        "p25_survival_ratio": p25_ratio,
        "comment_loop_bait_score": council.get("comment_loop_bait_score", 0.0),
    }
    return {col: round(_safe_finite(raw.get(col), 0.0), 5) for col in FEATURE_COLS}


def _classify_draft_status(p_beat_out: float, deficits: List[Dict[str, Any]]) -> Tuple[str, str]:
    if p_beat_out >= 0.85 or not deficits:
        return "OUTLIER_FRONTIER_READY", "Draft already sits at or above your niche's 10x outlier frontier — protect your top strengths and publish/A-B test."
    if p_beat_out >= 0.55:
        return "CLOSE_TO_OUTLIER_FRONTIER", "Close to outlier frontier — apply the top 1-2 targeted edits before posting."
    return "NEEDS_SURGICAL_REVISION", "Clear structural gaps vs outlier frontier — prioritize the top 3 edits below."


def compute_heuristic_score(
    draft_features: Dict[str, float],
    top_k: int = 3,
    has_speech: Optional[bool] = None,
) -> Dict[str, Any]:
    """Fallback scorer before matched-pair calibration (neutralizes verbal cols on silent clips)."""
    if has_speech is None:
        has_speech = not (
            _safe_finite(draft_features.get("hook_surprisal_mean_0_3s")) == 0.0
            and _safe_finite(draft_features.get("surprisal_entropy_rate_bps")) == 0.0
            and _safe_finite(draft_features.get("vocal_pitch_std_mean")) == 0.0
            and _safe_finite(draft_features.get("mean_curiosity_debt")) == 0.0
        )

    total_vs_flop = 0.0
    total_vs_out = 0.0
    deficits: List[Dict[str, Any]] = []
    strengths: List[Dict[str, Any]] = []
    attributions: Dict[str, float] = {}

    for col in FEATURE_COLS:
        w, center, scale = _HEURISTIC_WEIGHTS[col]
        if (not has_speech) and col in _SPEECH_ONLY_COLS:
            attributions[col] = 0.0
            continue
        val = _safe_finite(draft_features.get(col), center)
        z = float(np.clip((val - center) / scale, -2.5, 2.5))
        contrib = (w * z) * 0.28
        total_vs_flop += contrib
        target_z = 1.0 if w > 0 else -1.0
        target_val = max(0.0, center + target_z * scale)
        phi_vs_target = (w * (z - target_z)) * 0.28
        total_vs_out += phi_vs_target
        attributions[col] = round(phi_vs_target, 4)

        if phi_vs_target < -0.05:
            deficits.append(
                {
                    "feature": col,
                    "draft_value": round(val, 4),
                    "outlier_median_target": round(float(target_val), 4),
                    "learned_weight": round(w, 4),
                    "log_odds_deficit_phi": round(phi_vs_target, 4),
                    "projected_win_prob_gain": round(min(0.45, abs(phi_vs_target) * 0.20), 4),
                    "surgical_edit": EDIT_PLAYBOOK.get(col, f"Tune `{col}` toward {target_val:.2f}."),
                }
            )
        elif phi_vs_target > 0.02:
            strengths.append(
                {
                    "feature": col,
                    "draft_value": round(val, 4),
                    "outlier_median_target": round(float(target_val), 4),
                    "learned_weight": round(w, 4),
                    "log_odds_surplus_phi": round(phi_vs_target, 4),
                }
            )

    p_beat_flop = float(1.0 / (1.0 + math.exp(-np.clip(total_vs_flop, -10.0, 10.0))))
    # Exact sigmoid vs +1 SD outlier target (removes legacy 0.68 artificial ceiling!)
    p_beat_out = float(1.0 / (1.0 + math.exp(-np.clip(total_vs_out, -10.0, 10.0))))
    deficits.sort(key=lambda d: d["log_odds_deficit_phi"])
    strengths.sort(key=lambda d: d["log_odds_surplus_phi"], reverse=True)
    draft_status, status_note = _classify_draft_status(p_beat_out, deficits)

    return {
        "trust_gate": "UNCALIBRATED_HEURISTIC_MODE",
        "modality": "AUDIO_VISUAL" if has_speech else "VISUAL_ONLY_NO_SPEECH",
        "draft_status": draft_status,
        "frontier_status_note": status_note,
        "win_prob_vs_niche_flop_median": round(p_beat_flop, 4),
        "win_prob_vs_niche_outlier_median": round(p_beat_out, 4),
        "frontier_log_odds_gap": round(total_vs_out, 4),
        "top_3_surgical_edits": deficits[:top_k],
        "top_3_strengths": strengths[:top_k],
        "all_attributions": attributions,
    }


def generate_timestamped_fixes(
    telemetry: Dict[str, Any],
    diagnosis: Dict[str, Any],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Anchors surgical edit commands onto exact clickable video timestamps (no duplicate categories)."""
    tl = telemetry.get("timeline") or []
    cog = telemetry.get("cognitive") or {}
    debt = cog.get("curiosity_debt") or telemetry.get("curiosity_debt") or {}
    council = cog.get("persona_council") or telemetry.get("persona_council") or {}
    fixes: List[Dict[str, Any]] = []

    def _add(t_sec: float, severity: str, category: str, command: str) -> None:
        fixes.append(
            {
                "t_sec": round(max(0.0, _safe_finite(t_sec, 0.0)), 2),
                "severity": severity,
                "category": category,
                "command": command,
            }
        )

    # 1) Longest Zero-Exit-Ramp violation (worst swipe danger zone)
    intervals = debt.get("zero_exit_ramp_intervals") or []
    if intervals:
        s, e = max(intervals, key=lambda iv: float(iv[1]) - float(iv[0]))
        _add(s, "HIGH", "CURIOSITY_GAP", f"Curiosity Debt drops to 0 ({s}s-{e}s) — inject a micro-loop before closing prior loop.")

    # 2) Worst UI Safe-Zone collision
    if tl:
        worst_ui = max(tl, key=lambda r: _safe_finite(r.get("ui_hard_collision_pct")))
        if _safe_finite(worst_ui.get("ui_hard_collision_pct")) >= 18.0:
            _add(
                worst_ui["t_sec"],
                "HIGH",
                "UI_COLLISION",
                f"{_safe_finite(worst_ui['ui_hard_collision_pct']):.0f}% visual attention trapped behind UI buttons — move subject/caption into safe zone.",
            )

    # 3) Worst Sensory-Spam spike
    spam_rows = [
        r for r in tl if _safe_finite(r.get("pixel_chaos")) >= 0.45 and _safe_finite(r.get("signal_to_spam_ratio"), 9.9) < 0.9
    ]
    if spam_rows:
        worst_spam = min(spam_rows, key=lambda r: _safe_finite(r.get("signal_to_spam_ratio"), 9.9))
        _add(
            worst_spam["t_sec"],
            "MED",
            "SENSORY_SPAM",
            f"High pixel motion ({_safe_finite(worst_spam['pixel_chaos']):.2f}) with low semantic surprise — replace frantic transition with a clean reveal.",
        )

    # 4) Longest contiguous mid-video dead-air streak (ignoring t=0 pre-roll)
    best_run_s, best_run_len = -1, 0
    cur_s, cur_len = -1, 0
    for r in tl:
        t_r = int(_safe_finite(r.get("t_sec"), 0))
        if r.get("is_dead_air") and t_r > 0:
            if cur_len == 0:
                cur_s = t_r
            cur_len += 1
            if cur_len > best_run_len:
                best_run_s, best_run_len = cur_s, cur_len
        else:
            cur_len = 0
    if best_run_len > 0:
        _add(best_run_s, "MED", "DEAD_AIR", f"Cut {best_run_len}s silent dead-air gap starting at {best_run_s}s.")

    # 5) Earliest persona swipe cliff (p25)
    p25_s = council.get("p25_early_drop_s")
    dur = max(1.0, _safe_finite((telemetry.get("video_metadata") or {}).get("duration_sec"), 30.0))
    if p25_s is not None and not council.get("skipped_reason") and _safe_finite(p25_s) < 0.45 * dur:
        _add(float(p25_s), "HIGH", "EARLY_DROP", f"25% of simulated cynical viewers bounce by {_safe_finite(p25_s):.1f}s — sharpen stakes/pattern interrupt.")

    # Backfill from ranker top deficits using explicit _FEAT_TO_CAT deduplication
    existing_cats = {f["category"] for f in fixes}
    for edit in diagnosis.get("top_3_surgical_edits") or []:
        if len(fixes) >= top_k:
            break
        feat = str(edit.get("feature", ""))
        mapped_cat = _FEAT_TO_CAT.get(feat, feat.upper())
        if mapped_cat in existing_cats or feat.upper() in existing_cats:
            continue
        t_guess = (
            1.0
            if ("hook" in feat or "0_3s" in feat)
            else (max(0.0, dur - 2.5) if ("loop" in feat or "last15" in feat or "payoff" in feat) else 3.0)
        )
        _add(t_guess, "MED", mapped_cat, str(edit.get("surgical_edit", "")))
        existing_cats.add(mapped_cat)

    fixes.sort(key=lambda x: (0 if x["severity"] == "HIGH" else 1, x["t_sec"]))
    return fixes[:top_k]


_VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm")


def _find_role_video(pair_dir: Path, role_stem: str) -> Optional[Path]:
    for child in sorted(pair_dir.iterdir()):
        if child.is_file() and child.stem.lower() == role_stem and child.suffix.lower() in _VIDEO_EXTS:
            return child
    return None


def discover_drive_pairs(pairs_root: str | Path) -> List[Dict[str, Any]]:
    """Scans /MyDrive/NeuroLab/pairs/<creator_id>/<pair_id>/{outlier.*, flop.*, meta.json} (case-insensitive)."""
    root = Path(pairs_root)
    if not root.exists():
        return []
    records: List[Dict[str, Any]] = []
    for creator_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        creator_id = creator_dir.name
        for pair_dir in sorted(p for p in creator_dir.iterdir() if p.is_dir()):
            out_vid = _find_role_video(pair_dir, "outlier")
            flop_vid = _find_role_video(pair_dir, "flop")
            if not (out_vid and flop_vid):
                continue
            meta_path = pair_dir / "meta.json"
            meta: Dict[str, Any] = {}
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
                except Exception as exc:
                    warnings.warn(f"Skipping corrupt meta.json at {meta_path}: {exc}")
                    meta = {}
            records.append(
                {
                    "creator_id": meta.get("creator_id", creator_id),
                    "pair_id": f"{creator_id}/{pair_dir.name}",
                    "outlier_path": str(out_vid),
                    "flop_path": str(flop_vid),
                    "is_self_user": bool(meta.get("is_self_user", creator_id.upper() in ("SELF_USER", "SELF"))),
                    "posted_date": meta.get("posted_date"),
                    "outlier_views": meta.get("outlier_views"),
                    "flop_views": meta.get("flop_views"),
                }
            )
    return records


def compute_pair_weights(
    metas: Sequence[Dict[str, Any]],
    recency_half_life_days: float = 120.0,
    now_utc: Optional[datetime] = None,
) -> np.ndarray:
    """SELF_USER 2.0x->3.0x ramp * recency decay * log-view contrast, mean-normalized."""
    if not metas:
        return np.array([], dtype=np.float64)
    now = now_utc or datetime.now(timezone.utc)
    half_life = max(1.0, float(recency_half_life_days))
    n_self = sum(1 for m in metas if m.get("is_self_user"))
    self_mult = 2.0 + min(1.0, n_self / 10.0)

    weights = np.ones(len(metas), dtype=np.float64)
    for i, m in enumerate(metas):
        w_src = self_mult if m.get("is_self_user") else 1.0
        w_rec = 1.0
        if m.get("posted_date"):
            try:
                dt = datetime.fromisoformat(str(m["posted_date"]).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                days = max(0.0, (now - dt).total_seconds() / 86400.0)
                w_rec = max(0.35, 2.0 ** (-days / half_life))
            except (ValueError, TypeError, OverflowError):
                w_rec = 1.0
        w_con = 1.0
        if m.get("outlier_views") is not None and m.get("flop_views") is not None:
            o_v = _safe_finite(m.get("outlier_views"), -1.0)
            f_v = _safe_finite(m.get("flop_views"), -1.0)
            if o_v >= 0.0 and f_v >= 0.0:
                if o_v <= f_v:
                    warnings.warn(
                        f"Inverted or tied pair metadata ({m.get('pair_id', i)}): outlier_views={o_v} <= flop_views={f_v}. Downweighting to 0.15x."
                    )
                    w_con = 0.15
                else:
                    ratio = o_v / max(1.0, f_v)
                    w_con = float(np.clip(math.log10(max(1.1, ratio)), 0.5, 1.8))
        weights[i] = w_src * w_rec * w_con

    return weights / max(1e-9, float(np.mean(weights)))


def _fit_fold_scaler(
    x_pos_tr: np.ndarray,
    x_neg_tr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Fold-local median imputation + [2%, 98%] Winsorization + constant-column-safe StandardScaler."""
    stacked = np.vstack([x_pos_tr, x_neg_tr]).astype(np.float64, copy=True)
    stacked[~np.isfinite(stacked)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        col_meds = np.nanmedian(stacked, axis=0)
    col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0)
    inds = np.where(np.isnan(stacked))
    if len(inds[0]):
        stacked[inds] = np.take(col_meds, inds[1])

    lo = np.percentile(stacked, 2, axis=0)
    hi = np.percentile(stacked, 98, axis=0)
    clipped = np.clip(stacked, lo, hi)
    scaler = StandardScaler().fit(clipped)
    is_const = (hi - lo) < 1e-8
    scaler.scale_ = np.where((scaler.scale_ < 1e-8) | is_const, 1.0, scaler.scale_)
    return col_meds, lo, hi, scaler


def _transform_videos(
    x: np.ndarray,
    col_meds: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    scaler: StandardScaler,
) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).copy()
    arr[~np.isfinite(arr)] = np.nan
    inds = np.where(np.isnan(arr))
    if len(inds[0]):
        arr[inds] = np.take(col_meds, inds[1])
    return scaler.transform(np.clip(arr, lo, hi))


_SKLEARN_USE_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _fit_bt_logreg(delta_z: np.ndarray, weights: np.ndarray, C: float) -> LogisticRegression:
    """Exact intercept-free symmetric pairwise Bradley-Terry L2 logistic regression."""
    X_sym = np.vstack([delta_z, -delta_z])
    y_sym = np.concatenate([np.ones(len(delta_z), dtype=int), np.zeros(len(delta_z), dtype=int)])
    w_sym = np.concatenate([weights * 0.5, weights * 0.5])
    reg_kw = {"alpha": 1.0 / max(1e-9, C)} if _SKLEARN_USE_ALPHA else {"C": C}
    clf = LogisticRegression(fit_intercept=False, solver="lbfgs", max_iter=1000, **reg_kw)
    clf.fit(X_sym, y_sym, sample_weight=w_sym)
    return clf


def _pairwise_acc(margins: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    """Tie-symmetric pairwise accuracy: exact 0.0 margin scores 0.5 (matches sign-flip symmetry!)."""
    scores = np.where(margins > 1e-12, 1.0, np.where(margins < -1e-12, 0.0, 0.5))
    return float(np.average(scores, weights=weights)) if weights is not None else float(np.mean(scores))


def _tune_C_inner(
    delta_z_tr: np.ndarray,
    groups_tr: np.ndarray,
    weights_tr: np.ndarray,
    C_grid: np.ndarray,
) -> float:
    n_tr = len(delta_z_tr)
    if n_tr < 2:
        return float(C_grid[len(C_grid) // 2])
    unique_g = np.unique(groups_tr)
    if len(unique_g) >= 3:
        splitter = LeaveOneGroupOut() if len(unique_g) <= 8 else GroupKFold(n_splits=5)
        splits = list(splitter.split(delta_z_tr, groups=groups_tr))
    else:
        n_sp = min(5, n_tr)
        splits = list(KFold(n_splits=n_sp, shuffle=True, random_state=42).split(delta_z_tr))

    best_C = float(C_grid[len(C_grid) // 2])
    best_ll = float("inf")
    for C in C_grid:
        oof_margins = np.zeros(n_tr, dtype=np.float64)
        for tr_i, va_i in splits:
            clf = _fit_bt_logreg(delta_z_tr[tr_i], weights_tr[tr_i], float(C))
            oof_margins[va_i] = delta_z_tr[va_i] @ clf.coef_[0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(oof_margins, -30.0, 30.0)))
        ll = float(np.average(-np.log(np.clip(probs, 1e-7, 1.0)), weights=weights_tr))
        if ll < best_ll:
            best_ll, best_C = ll, float(C)
    return best_C


class MatchedPairBradleyTerryRanker:
    """Pairwise Delta-Phi Bradley-Terry ranker with strict LOOCV + solo SELF_USER fallback."""

    def __init__(self, feature_names: Sequence[str] = FEATURE_COLS, C_grid: Optional[np.ndarray] = None):
        self.feature_names = list(feature_names)
        self.C_grid = C_grid if C_grid is not None else np.logspace(-3, 1, 17)
        self.col_medians_: Optional[np.ndarray] = None
        self.lo_: Optional[np.ndarray] = None
        self.hi_: Optional[np.ndarray] = None
        self.scaler_: Optional[StandardScaler] = None
        self.weights_: Optional[np.ndarray] = None
        self.best_C_: float = 0.1
        self.z_outlier_med_: Optional[np.ndarray] = None
        self.z_flop_med_: Optional[np.ndarray] = None
        self.x_outlier_med_: Optional[np.ndarray] = None
        self.validation_report_: Dict[str, Any] = {}

    def fit_and_validate(
        self,
        X_pos: np.ndarray,
        X_neg: np.ndarray,
        creator_ids: Sequence[str],
        metas: Optional[Sequence[Dict[str, Any]]] = None,
        n_permutations: int = 500,
        rng_seed: int = 42,
        allow_single_creator_fallback: bool = True,
    ) -> Dict[str, Any]:
        X_pos = np.asarray(X_pos, dtype=np.float64)
        X_neg = np.asarray(X_neg, dtype=np.float64)
        groups = np.asarray(creator_ids)
        if X_pos.ndim != 2 or X_pos.shape != X_neg.shape:
            raise ValueError(f"X_pos and X_neg must be matching 2D arrays; got {X_pos.shape} vs {X_neg.shape}.")
        n_pairs, n_feats = X_pos.shape
        if n_feats != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {n_feats}.")
        if len(groups) != n_pairs:
            raise ValueError(f"creator_ids length {len(groups)} != n_pairs {n_pairs}.")
        if n_pairs < 4:
            raise ValueError(f"Need at least 4 matched pairs for calibration, got {n_pairs}.")

        pair_w = compute_pair_weights(metas) if metas is not None else np.ones(n_pairs, dtype=np.float64)
        unique_creators = np.unique(groups)
        n_creators = len(unique_creators)

        if n_creators >= 2:
            cv_strategy = "LEAVE_ONE_CREATOR_OUT_CV"
            outer_splits = list(LeaveOneGroupOut().split(X_pos, groups=groups))
            boundary_note = "Cross-creator generalization verified via Leave-One-Creator-Out CV."
        else:
            if not allow_single_creator_fallback:
                raise ValueError("Need at least 2 distinct creators for Leave-One-Creator-Out CV.")
            cv_strategy = "SINGLE_CREATOR_INTERNAL_CV"
            n_sp = n_pairs if n_pairs <= 8 else 5
            outer_splits = list(KFold(n_splits=n_sp, shuffle=True, random_state=rng_seed).split(X_pos))
            boundary_note = (
                "Validated via within-creator CV only (1 creator). Valid for personal channel A/B iteration; "
                "add >=3 more creators to claim cross-creator niche generalization."
            )

        oof_margins = np.zeros(n_pairs, dtype=np.float64)
        fold_Cs: List[float] = []
        fold_cache = []

        for tr_i, te_i in outer_splits:
            col_meds, lo, hi, scaler = _fit_fold_scaler(X_pos[tr_i], X_neg[tr_i])
            dz_tr = _transform_videos(X_pos[tr_i], col_meds, lo, hi, scaler) - _transform_videos(X_neg[tr_i], col_meds, lo, hi, scaler)
            dz_te = _transform_videos(X_pos[te_i], col_meds, lo, hi, scaler) - _transform_videos(X_neg[te_i], col_meds, lo, hi, scaler)
            best_C = _tune_C_inner(dz_tr, groups[tr_i], pair_w[tr_i], self.C_grid)
            fold_Cs.append(best_C)
            clf = _fit_bt_logreg(dz_tr, pair_w[tr_i], best_C)
            oof_margins[te_i] = dz_te @ clf.coef_[0]
            fold_cache.append((tr_i, te_i, dz_tr, dz_te, best_C))

        obs_acc = _pairwise_acc(oof_margins)
        obs_w_acc = _pairwise_acc(oof_margins, weights=pair_w)
        y_sym = np.concatenate([np.ones(n_pairs, dtype=int), np.zeros(n_pairs, dtype=int)])
        s_sym = np.concatenate([oof_margins, -oof_margins])
        obs_auc = 0.5 if np.allclose(s_sym, 0.0) else float(roc_auc_score(y_sym, s_sym))
        def _oof_logloss(margins: np.ndarray) -> float:
            probs = 1.0 / (1.0 + np.exp(-np.clip(margins, -30.0, 30.0)))
            return float(np.mean(-np.log(np.clip(probs, 1e-7, 1.0))))

        obs_logloss = _oof_logloss(oof_margins)

        # Symmetry-aware sign-flip permutation test using strictly proper OOF log-loss
        # (lower is better): exact 2^(n-1) enumeration for n <= 10!
        min_achievable_p = 1.0 / (2 ** max(0, n_pairs - 1)) if n_pairs <= 20 else 1.0 / (n_permutations + 1)
        if n_pairs <= 10:
            sign_vecs = [np.array([1.0, *tail], dtype=np.float64) for tail in itertools.product((-1.0, 1.0), repeat=n_pairs - 1)]
            perm_accs = np.zeros(len(sign_vecs), dtype=np.float64)
            perm_lls = np.zeros(len(sign_vecs), dtype=np.float64)
            for b, signs in enumerate(sign_vecs):
                pm = np.zeros(n_pairs, dtype=np.float64)
                for tr_i, te_i, dz_tr, dz_te, best_C in fold_cache:
                    clf_p = _fit_bt_logreg(dz_tr * signs[tr_i, None], pair_w[tr_i], best_C)
                    pm[te_i] = (dz_te * signs[te_i, None]) @ clf_p.coef_[0]
                perm_accs[b] = _pairwise_acc(pm)
                perm_lls[b] = _oof_logloss(pm)
            p_val = float(np.sum(perm_lls <= obs_logloss + 1e-12) / len(sign_vecs))
            perm_mode = "exact_enumeration"
        else:
            rng = np.random.default_rng(rng_seed)
            perm_accs = np.zeros(n_permutations, dtype=np.float64)
            perm_lls = np.zeros(n_permutations, dtype=np.float64)
            for b in range(n_permutations):
                signs = rng.choice(np.array([-1.0, 1.0]), size=n_pairs)
                pm = np.zeros(n_pairs, dtype=np.float64)
                for tr_i, te_i, dz_tr, dz_te, best_C in fold_cache:
                    clf_p = _fit_bt_logreg(dz_tr * signs[tr_i, None], pair_w[tr_i], best_C)
                    pm[te_i] = (dz_te * signs[te_i, None]) @ clf_p.coef_[0]
                perm_accs[b] = _pairwise_acc(pm)
                perm_lls[b] = _oof_logloss(pm)
            p_val = float((1 + np.sum(perm_lls <= obs_logloss + 1e-12)) / (n_permutations + 1))
            perm_mode = "monte_carlo"

        if n_creators >= 2:
            if obs_acc >= 0.70 and p_val < 0.05 and n_creators >= 4:
                trust_gate = "VERIFIED_NICHE_SIGNAL"
            elif obs_acc >= 0.60 and p_val < 0.15:
                trust_gate = "EMERGING_SIGNAL_COLLECT_MORE_PAIRS"
            else:
                trust_gate = "NOISE_WARNING_DO_NOT_TRUST_WEIGHTS"
        else:
            if obs_acc >= 0.70 and p_val < 0.05 and n_pairs >= 6:
                trust_gate = "SELF_CALIBRATED_SINGLE_CREATOR"
            elif obs_acc >= 0.60 and p_val < 0.15:
                trust_gate = "EMERGING_SELF_SIGNAL_COLLECT_MORE_PAIRS"
            else:
                trust_gate = "NOISE_WARNING_DO_NOT_TRUST_WEIGHTS"

        self.col_medians_, self.lo_, self.hi_, self.scaler_ = _fit_fold_scaler(X_pos, X_neg)
        z_pos = _transform_videos(X_pos, self.col_medians_, self.lo_, self.hi_, self.scaler_)
        z_neg = _transform_videos(X_neg, self.col_medians_, self.lo_, self.hi_, self.scaler_)
        dz_all = z_pos - z_neg
        self.best_C_ = float(np.median(fold_Cs))
        final_clf = _fit_bt_logreg(dz_all, pair_w, self.best_C_)
        self.weights_ = final_clf.coef_[0].copy()
        self.z_outlier_med_ = np.median(z_pos, axis=0)
        self.z_flop_med_ = np.median(z_neg, axis=0)
        self.x_outlier_med_ = np.median(X_pos, axis=0)
        # Ensure median target itself is strictly finite
        self.x_outlier_med_ = np.where(np.isfinite(self.x_outlier_med_), self.x_outlier_med_, self.col_medians_)

        ranked_weights = sorted(
            [{"feature": f, "weight": round(float(w), 4)} for f, w in zip(self.feature_names, self.weights_)],
            key=lambda d: abs(d["weight"]),
            reverse=True,
        )

        self.validation_report_ = {
            "trust_gate": trust_gate,
            "cv_strategy": cv_strategy,
            "statistical_boundary_note": boundary_note,
            "n_pairs": int(n_pairs),
            "n_creators": int(n_creators),
            "loco_pairwise_accuracy": round(obs_acc, 4),
            "loco_weighted_accuracy": round(obs_w_acc, 4),
            "loco_symmetric_roc_auc": round(obs_auc, 4),
            "loco_log_loss": round(obs_logloss, 4),
            "naive_chance_log_loss": round(math.log(2.0), 4),
            "permutation_mode": perm_mode,
            "permutation_statistic": "oof_log_loss",
            "permutation_p_value": round(p_val, 4),
            "min_achievable_p_value": round(min_achievable_p, 4),
            "permutation_null_mean_acc": round(float(np.mean(perm_accs)), 4),
            "permutation_null_mean_log_loss": round(float(np.mean(perm_lls)), 4),
            "selected_C": round(self.best_C_, 5),
            "signed_feature_weights": ranked_weights,
        }
        return self.validation_report_

    def diagnose_draft(self, draft_features: Dict[str, Any], top_k: int = 3) -> Dict[str, Any]:
        assert self.weights_ is not None and self.scaler_ is not None
        assert self.lo_ is not None and self.hi_ is not None
        assert self.z_outlier_med_ is not None and self.z_flop_med_ is not None and self.x_outlier_med_ is not None
        col_meds = self.col_medians_ if self.col_medians_ is not None else np.zeros(len(self.feature_names), dtype=np.float64)

        imputed: List[str] = []
        vals: List[float] = []
        for j, f in enumerate(self.feature_names):
            raw_v = draft_features.get(f)
            fv = _safe_finite(raw_v, float("nan"))
            if not math.isfinite(fv):
                vals.append(float(col_meds[j]))
                imputed.append(f)
            else:
                vals.append(fv)

        x_draft = np.array([vals], dtype=np.float64)
        z_draft = _transform_videos(x_draft, col_meds, self.lo_, self.hi_, self.scaler_)[0]

        margin_vs_out = float(self.weights_ @ (z_draft - self.z_outlier_med_))
        margin_vs_flop = float(self.weights_ @ (z_draft - self.z_flop_med_))
        p_beat_out = float(1.0 / (1.0 + math.exp(-np.clip(margin_vs_out, -30.0, 30.0))))
        p_beat_flop = float(1.0 / (1.0 + math.exp(-np.clip(margin_vs_flop, -30.0, 30.0))))

        phi = self.weights_ * (z_draft - self.z_outlier_med_)
        deficits: List[Dict[str, Any]] = []
        strengths: List[Dict[str, Any]] = []
        for j, fname in enumerate(self.feature_names):
            if phi[j] < 0:
                p_if_fixed = float(1.0 / (1.0 + math.exp(-np.clip(margin_vs_out - phi[j], -30.0, 30.0))))
                deficits.append(
                    {
                        "feature": fname,
                        "draft_value": round(float(x_draft[0, j]), 4),
                        "outlier_median_target": round(float(self.x_outlier_med_[j]), 4),
                        "learned_weight": round(float(self.weights_[j]), 4),
                        "log_odds_deficit_phi": round(float(phi[j]), 4),
                        "projected_win_prob_gain": round(p_if_fixed - p_beat_out, 4),
                        "surgical_edit": EDIT_PLAYBOOK.get(
                            fname,
                            f"Move `{fname}` from {x_draft[0, j]:.2f} toward outlier median {self.x_outlier_med_[j]:.2f}.",
                        ),
                    }
                )
            elif phi[j] > 0.02:
                strengths.append(
                    {
                        "feature": fname,
                        "draft_value": round(float(x_draft[0, j]), 4),
                        "outlier_median_target": round(float(self.x_outlier_med_[j]), 4),
                        "learned_weight": round(float(self.weights_[j]), 4),
                        "log_odds_surplus_phi": round(float(phi[j]), 4),
                    }
                )
        deficits.sort(key=lambda d: d["log_odds_deficit_phi"])
        strengths.sort(key=lambda d: d["log_odds_surplus_phi"], reverse=True)
        draft_status, status_note = _classify_draft_status(p_beat_out, deficits)

        return {
            "trust_gate": self.validation_report_.get("trust_gate"),
            "draft_status": draft_status,
            "frontier_status_note": status_note,
            "imputed_features": imputed,
            "win_prob_vs_niche_flop_median": round(p_beat_flop, 4),
            "win_prob_vs_niche_outlier_median": round(p_beat_out, 4),
            "frontier_log_odds_gap": round(margin_vs_out, 4),
            "top_3_surgical_edits": deficits[:top_k],
            "top_3_strengths": strengths[:top_k],
            "all_attributions": {f: round(float(phi[j]), 4) for j, f in enumerate(self.feature_names)},
        }

    def save(self, path: str | Path) -> None:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, str(dst))

    @staticmethod
    def load(path: str | Path) -> "MatchedPairBradleyTerryRanker":
        return joblib.load(str(path))
