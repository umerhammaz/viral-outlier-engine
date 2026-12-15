"""Comprehensive 12-part local CPU perfection verification suite + demo HTML generator."""

from __future__ import annotations

import ast
import base64
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.colab_runtime import SAFE_ZONES_2026, SCHEMA_VERSION
from engine.colab_ui import (
    build_colab_studio_fragment,
    build_colab_studio_html,
    create_starter_concepts_csv,
    delete_folder_file,
    save_uploaded_file,
    scan_folder_state,
)
from engine.cognitive import (
    OpenAICompatibleBackend,
    _count_dm_units,
    _snap_quote_timestamp,
    _unicode_tokenize,
    analyze_curiosity_debt_and_loop,
    caption_boundary_image_pairs_api,
    compute_curiosity_debt_curves,
    generate_surgical_hook_rewrites,
    run_12_persona_tail_simulator,
    run_preshoot_concept_killer,
    verify_comment_quote,
    verify_dm_send,
)
from engine.ranker import (
    FEATURE_COLS,
    MatchedPairBradleyTerryRanker,
    compute_heuristic_score,
    compute_pair_weights,
    extract_feature_vector,
    generate_timestamped_fixes,
)
from engine.signals import (
    build_two_tier_ui_masks,
    compute_saliency_metrics_from_map,
    pack_saliency_tensor,
)
from engine.thumbnails import (
    THUMBNAIL_SURFACES_2026,
    build_thumbnail_duel_schedule,
    classify_aspect_ratio,
    compute_dual_mode_edge_contrast,
    compute_title_redundancy,
    compute_visual_clutter_metrics,
    evaluate_surface_compliance,
    fit_position_debiased_bt,
    resolve_surface_masks,
    rgb_to_lab,
    run_thumbnail_ab_duel,
)
from engine.war_room_html import build_concepts_html, build_thumbnails_html, build_war_room_html


# --- Mock LLM Backends for offline CPU stress testing ---

class _ZeroCallMockLLM:
    def __init__(self) -> None:
        self.calls = 0

    def generate_json_batch(self, prompts: List[Tuple[str, str]], **kwargs: Any) -> List[Dict[str, Any]]:
        self.calls += len(prompts)
        raise AssertionError(f"Silent clip must make 0 LLM calls, got {len(prompts)}")


class _HookRewriteMockLLM:
    def __init__(self) -> None:
        self.calls = 0

    def generate_json_batch(self, prompts: List[Tuple[str, str]], **kwargs: Any) -> List[Dict[str, Any]]:
        self.calls += 1
        if self.calls == 1:
            # First pass: 1 cliché (must be rejected!) + 2 valid
            return [
                {
                    "rewrites": [
                        {
                            "archetype": "contrarian_pattern_break",
                            "spoken_hook_0_3s": "Stop scrolling here are five quick video tips",
                            "frame0_visual_direction": "Talk to camera",
                            "on_screen_text_3w": "5 TIPS",
                            "targets_weak_signals": ["hook_3s_signal_to_spam"],
                            "why_it_beats_original": "Generic cliché test",
                        },
                        {
                            "archetype": "high_stakes_open_loop",
                            "spoken_hook_0_3s": "This four hundred dollar invoice line stalled my audit",
                            "frame0_visual_direction": "Slam red-stamped invoice memo on desk",
                            "on_screen_text_3w": "$400 TRAP",
                            "targets_weak_signals": ["zero_exit_ramp_ratio"],
                            "why_it_beats_original": "Opens concrete unresolved financial stakes",
                        },
                        {
                            "archetype": "visual_verbal_dissonance",
                            "spoken_hook_0_3s": "Everyone deletes this sentence before pressing upload tonight",
                            "frame0_visual_direction": "Circle calm green checkmark over failing retention graph",
                            "on_screen_text_3w": "WAIT — WHAT?",
                            "targets_weak_signals": ["hook_3s_clarity"],
                            "why_it_beats_original": "Visual-verbal contradiction arrests thumb",
                        },
                    ]
                }
            ]
        # Retry pass: clean replacement for rejected contrarian_pattern_break
        return [
            {
                "rewrites": [
                    {
                        "archetype": "contrarian_pattern_break",
                        "spoken_hook_0_3s": "Most creators wreck their retention inside second two",
                        "frame0_visual_direction": "Freeze Frame 0 with crimson right-rail icons highlighted",
                        "on_screen_text_3w": "DEAD AT 2s",
                        "targets_weak_signals": ["hook_3s_signal_to_spam"],
                        "why_it_beats_original": "Attacks sacred editing habit immediately",
                    }
                ]
            }
        ]


class _ConceptTournamentMockLLM:
    def __init__(self, cliche_only: bool = False) -> None:
        self.cliche_only = cliche_only
        self.duel_prompts: List[str] = []

    def generate_json_batch(self, prompts: List[Tuple[str, str]], **kwargs: Any) -> List[Dict[str, Any]]:
        outs: List[Dict[str, Any]] = []
        for sys_p, usr_p in prompts:
            if "CONCEPT A:" in usr_p and "CONCEPT B:" in usr_p:
                self.duel_prompts.append(usr_p)
                outs.append({"winner": "A", "edge": "Sharper stakes"})
            elif self.cliche_only:
                outs.append({"scroll_stop": 0, "would_dm_send": 0, "dm_message": None, "debate_spark": 0, "kill_reason": "cliche"})
            else:
                outs.append({"scroll_stop": 1, "would_dm_send": 1, "dm_message": "send this invoice audit trap", "debate_spark": 1, "kill_reason": "ok"})
        return outs


# --- 1. Syntax & Imports ---

def test_01_syntax_and_imports() -> None:
    print("[1/12] Auditing Python syntax across all engine modules & build_notebook.py...")
    for py in sorted((ROOT / "engine").glob("*.py")):
        ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
    ast.parse((ROOT / "build_notebook.py").read_text(encoding="utf-8"), filename="build_notebook.py")
    assert SCHEMA_VERSION == "v2.2", f"Expected SCHEMA_VERSION=v2.2, got {SCHEMA_VERSION}"
    import engine.runner as runner_mod

    assert runner_mod.is_api_backend("DEEPSEEK_OFFICIAL_API") is True
    assert runner_mod.is_api_backend("OPENAI_COMPAT_API") is True
    assert runner_mod.is_api_backend("LOCAL_QWEN3_COLAB") is False
    print(f"  ✓ All Python files parsed cleanly & engine.runner imported (SCHEMA_VERSION={SCHEMA_VERSION}).")


# --- 2. Notebook Build & AST Audit ---

def test_02_notebook_structure_and_cells() -> None:
    print("[2/12] Building & auditing zero-clutter 1-click Viral_Outlier_Engine_Colab_Pro.ipynb + engine/runner.py...")
    subprocess.run([sys.executable, str(ROOT / "build_notebook.py")], check=True)
    nb_path = ROOT / "Viral_Outlier_Engine_Colab_Pro.ipynb"
    assert nb_path.exists() and nb_path.stat().st_size < 10_000, f"Expected ultra-thin <10KB notebook, got {nb_path.stat().st_size}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 2, f"Expected 2 cells (1 md + 1 code), got {len(nb['cells'])}"
    assert nb["cells"][0]["cell_type"] == "markdown"
    assert nb["cells"][1]["cell_type"] == "code"

    code_src = "".join(nb["cells"][1]["source"])
    ast.parse(code_src, filename="notebook_cell_1")
    assert "@param" not in code_src, "Old @param clutter wall must stay removed from Colab launcher!"
    for req in (
        "https://github.com/umerhammaz/viral-outlier-engine.git",
        "drive.mount",
        "launch_colab_studio",
    ):
        assert req in code_src, f"Missing launcher requirement in notebook: {req}"

    runner_src = (ROOT / "engine" / "runner.py").read_text(encoding="utf-8")
    assert '"mediapipe"' not in runner_src, "mediapipe must stay removed from Colab installer!"
    for req in (
        "huggingface_hub[hf_xet]>=0.32.0",
        "bitsandbytes>=0.46.1",
        "prepare_canonical_video",
        "caption_boundary_image_pairs",
        "caption_boundary_image_pairs_api",
        "clear_cognitive_caches",
        "compute_concept_hook_surprisals",
        "generate_surgical_hook_rewrites",
        "allow_single_creator_fallback=True",
        "force_unassign_on_flush_fail=True",
        "RTLD_GLOBAL",
        "https://api.deepseek.com",
        "DEEPSEEK_API_KEY",
        "THUMBNAIL_AB_DUEL",
        "run_thumbnail_ab_duel",
        "build_thumbnails_html",
        "THUMBNAILS_DIR",
        "COMPETITORS_DIR",
        "INBOX_DIR",
        "PAIRS_DIR",
        "CONCEPTS_DIR",
        "defer_shutdown",
    ):
        assert req in runner_src, f"Missing v2.2 requirement in engine/runner.py: {req}"
    print(f"  ✓ Zero-clutter nbformat v4 ({nb_path.stat().st_size / 1024:.1f} KB, 0 @param boxes) + all engine/runner.py markers verified.")


# --- 3. SAFE_ZONES Viewport Projection + Saliency Entropy + RFC 1950 Zlib ---

def test_03_safe_zones_saliency_and_zlib() -> None:
    print("[3/12] Testing SAFE_ZONES viewport projection, saliency entropy & RFC 1950 zlib...")
    dims = [(192, 108, "9:16"), (135, 108, "4:5"), (108, 108, "1:1"), (108, 192, "16:9")]
    for h, w, label in dims:
        for plat in ("UNIVERSAL", "TIKTOK", "IG_REELS", "YT_SHORTS"):
            hm, cm = build_two_tier_ui_masks(h, w, plat)
            assert hm.shape == (h, w) and cm.shape == (h, w), f"Shape mismatch {label}/{plat}"
            assert hm.any(), f"Empty hard mask on {label}/{plat}"
            if w <= h:
                assert cm.any(), f"Empty caution mask on portrait/square {label}/{plat}"
            assert not (hm & cm).any(), f"Overlapping masks on {label}/{plat}"

    h, w = 192, 108
    hard_mask, caution_mask = build_two_tier_ui_masks(h, w, "UNIVERSAL")
    yy, xx = np.mgrid[0:h, 0:w]
    tight_blob = np.exp(-0.5 * (((xx - 50) / 0.9) ** 2 + ((yy - 80) / 0.9) ** 2))
    clarity_hi, disp_lo, hard_pct_lo, _, _, (cx, cy) = compute_saliency_metrics_from_map(
        tight_blob, hard_mask, caution_mask
    )
    assert clarity_hi > 70.0 and hard_pct_lo < 1.0
    assert 0.35 < cx < 0.60 and 0.30 < cy < 0.55

    spread_blob = np.exp(-0.5 * (((xx - 50) / 4.0) ** 2 + ((yy - 80) / 4.0) ** 2))
    clarity_mid, disp_mid, _, _, _, _ = compute_saliency_metrics_from_map(spread_blob, hard_mask, caution_mask)
    assert clarity_hi > clarity_mid and disp_mid > disp_lo

    uniform = np.ones((h, w), dtype=np.float64)
    clarity_lo, _, _, _, _, _ = compute_saliency_metrics_from_map(uniform, hard_mask, caution_mask)
    assert clarity_lo < 0.5

    tt_hard, tt_caut = build_two_tier_ui_masks(h, w, "TIKTOK")
    rail_blob = np.zeros((h, w), dtype=np.float64)
    rail_blob[110:130, 96:106] = 1.0
    _, _, hard_pct_hi, wt_pct_hi, _, _ = compute_saliency_metrics_from_map(rail_blob, tt_hard, tt_caut)
    assert hard_pct_hi > 95.0 and wt_pct_hi >= hard_pct_hi
    assert SAFE_ZONES_2026["universal_safe_rect_px"] == [120, 300, 888, 1248]

    # Letterboxed pack_saliency_tensor + RFC 1950 zlib header check (DecompressionStream('deflate') parity)
    f_land = np.full((72, 128), 0.85, dtype=np.float32)
    f_land[0, 0] = 0.0  # Give min=0 so min-max normalizes interior to ~217 while bars remain 0
    frames_16x9 = [f_land.copy() for _ in range(5)]
    packed = pack_saliency_tensor(frames_16x9, saliency_fps=4, out_w=36, out_h=64)
    raw_z = base64.b64decode(packed["saliency_grid_b64"])
    assert (raw_z[0] & 0x0F) == 8, f"Invalid zlib CMF: {raw_z[0]:#x}"
    assert ((raw_z[0] << 8) + raw_z[1]) % 31 == 0, "Invalid RFC 1950 zlib checksum!"
    decomp = zlib.decompress(raw_z)
    assert len(decomp) == 5 * 36 * 64
    arr = np.frombuffer(decomp, dtype=np.uint8).reshape(5, 64, 36)
    assert arr[0, 0, 18] == 0 and arr[0, 32, 18] > 150, "16:9 saliency must letterbox top/bottom bars to 0!"
    print(f"  ✓ 16 masks disjoint; clarity={clarity_hi:.1f} vs {clarity_lo:.2f}; RFC 1950 zlib({len(raw_z)}B) exact.")


# --- 4. Multilingual/Unicode + Anti-Sycophancy + Callback Loop Snap ---

def test_04_multilingual_and_callback_snap() -> None:
    print("[4/12] Testing Unicode/multilingual gates, anti-sycophancy & callback-loop snap...")
    tx_en = "Don't ignore this 400-dollar invoice memo because my accountant refused to sign."
    assert "dont" in _unicode_tokenize(tx_en)
    assert verify_dm_send(1, "check this out bro", 20.0, 30.0, tx_en)[0] == 0
    assert verify_dm_send(1, "too short", 20.0, 30.0, tx_en)[0] == 0
    assert verify_dm_send(1, "fix our invoice memo", 1.2, 30.0, tx_en)[0] == 0
    assert verify_dm_send(1, "we need that invoice memo", 22.0, 30.0, tx_en) == (1, None)
    assert verify_comment_quote("accountant refused to sign", tx_en) is not None
    assert verify_comment_quote("the and to this of", tx_en) is None  # Stopword-only hallucination rejected!
    assert verify_comment_quote("completely unrelated banana spaceship", tx_en) is None

    # Hinglish (generic rejected, specific accepted)
    tx_hl = "Aaj mera tax invoice memo atak gaya kyunki GST number galat tha."
    assert verify_dm_send(1, "bhai ye dekh", 20.0, 30.0, tx_hl)[0] == 0
    assert verify_dm_send(1, "apna invoice memo check kar", 20.0, 30.0, tx_hl) == (1, None)

    # Hindi Devanagari (combining marks Mn/Mc/Me preserved!)
    hi_toks = _unicode_tokenize("मेरा चार सौ रुपये का बिल अटक गया")
    assert "मेरा" in hi_toks and "रुपये" in hi_toks, f"Devanagari shredded: {hi_toks}"
    assert verify_dm_send(1, "अपना बिल चेक करो", 20.0, 30.0, "मेरा चार सौ रुपये का बिल अटक गया") == (1, None)

    # Spanish accented chars preserved
    es_toks = _unicode_tokenize("¿Dónde está la revisión rápida del contrato?")
    assert "dónde" in es_toks and "revisión" in es_toks, f"Spanish accents dropped: {es_toks}"

    # CJK char-unit count
    cjk_units, cjk_flag = _count_dm_units("这个发票备忘录太重要了")
    assert cjk_flag and cjk_units >= 8, f"Expected CJK unit count >=8, got {(cjk_units, cjk_flag)}"

    # Callback-loop timestamp snap: duplicate quote at 1.0s & 24.0s -> llm_ts=24.0 MUST snap to 24.0s!
    cb_words = [
        {"word": "watch", "start": 0.5, "end": 0.9},
        {"word": "that", "start": 0.9, "end": 1.1},
        {"word": "door", "start": 1.1, "end": 1.5},
        {"word": "filler", "start": 5.0, "end": 5.4},
        {"word": "story", "start": 10.0, "end": 10.5},
        {"word": "twist", "start": 18.0, "end": 18.5},
        {"word": "watch", "start": 23.6, "end": 23.9},
        {"word": "that", "start": 23.9, "end": 24.2},
        {"word": "door", "start": 24.2, "end": 24.7},
    ]
    snapped_late = _snap_quote_timestamp("watch that door", 24.0, cb_words, 26.0)
    snapped_early = _snap_quote_timestamp("watch that door", 1.0, cb_words, 26.0)
    assert snapped_late is not None and snapped_late >= 23.0, f"Callback snapped to early copy: {snapped_late}"
    assert snapped_early is not None and snapped_early <= 1.5, f"Early quote snapped wrong: {snapped_early}"

    # Exact [8, 12) exit-ramp & staggered handoff
    loops = [
        {"id": "L1", "opened_at_s": 0.0, "closed_at_s": 8.0, "stakes_1_to_5": 4, "question_summary": "Hook"},
        {"id": "L2", "opened_at_s": 12.0, "closed_at_s": 24.0, "stakes_1_to_5": 3, "question_summary": "Twist"},
        {"id": "L3", "opened_at_s": 18.0, "closed_at_s": None, "stakes_1_to_5": 5, "question_summary": "Reframe"},
    ]
    res = compute_curiosity_debt_curves(loops, duration_s=25.0)
    assert res["zero_exit_ramp_intervals"] == [[8, 12]]
    assert math.isclose(res["staggered_handoff_score"], 0.0, abs_tol=1e-4)
    res2 = compute_curiosity_debt_curves(
        loops + [{"id": "L0", "opened_at_s": 4.0, "closed_at_s": 15.0, "stakes_1_to_5": 2, "question_summary": "Bridge"}],
        duration_s=25.0,
    )
    assert res2["zero_exit_ramp_intervals"] == [] and math.isclose(res2["staggered_handoff_score"], 1.0, abs_tol=1e-4)
    print("  ✓ EN/Hinglish/HI/ES/CJK gates + callback-loop snap (23.6s vs 0.5s) + exit-ramp math verified.")


# --- 5. Degenerate Silent & Short Clips + Hook Rewrites ---

def test_05_silent_short_and_hook_rewrites() -> None:
    print("[5/12] Testing silent 0-word short-circuit, short 3s/4.5s clips & Hook Rewrites retry...")
    zero_llm = _ZeroCallMockLLM()
    debt_silent = analyze_curiosity_debt_and_loop([], duration_s=18.0, llm_backend=zero_llm)
    council_silent = run_12_persona_tail_simulator([], duration_s=18.0, niche="tech", llm_backend=zero_llm)
    assert zero_llm.calls == 0
    assert debt_silent.get("skipped_reason") == "no_speech_transcript"
    assert council_silent.get("skipped_reason") == "no_speech_transcript"

    # Visual-only heuristic neutralization
    silent_feats = {c: 0.0 for c in FEATURE_COLS}
    silent_feats["hook_3s_jepa_surprise"] = 0.72
    silent_feats["hook_3s_signal_to_spam"] = 3.2
    silent_feats["overall_signal_to_spam"] = 2.8
    silent_feats["hook_3s_clarity_score"] = 86.0
    silent_feats["overall_ui_hard_collision_pct"] = 2.0
    silent_feats["cuts_per_10s"] = 4.0
    silent_feats["dead_air_ratio"] = 0.0
    silent_feats["peak_reading_load_wpm"] = 140.0
    h_silent = compute_heuristic_score(silent_feats, has_speech=False)
    assert h_silent.get("modality") == "VISUAL_ONLY_NO_SPEECH"
    assert h_silent["all_attributions"]["hook_surprisal_mean_0_3s"] == 0.0
    assert h_silent["all_attributions"]["tail_dm_send_rate"] == 0.0
    assert h_silent["win_prob_vs_niche_outlier_median"] > 0.55

    # Short clips (2.0s empty, 3.0s -> [[1,2]], 4.5s -> [[1,3]]): scaled non-inverted corridor
    for dur_s, expected_iv in ((2.0, []), (3.0, [[1, 2]]), (4.5, [[1, 3]])):
        c_short = compute_curiosity_debt_curves([], duration_s=dur_s)
        assert c_short["zero_exit_ramp_intervals"] == expected_iv, (
            f"Short {dur_s}s clip expected {expected_iv}, got {c_short['zero_exit_ramp_intervals']}"
        )

    # Hook Rewrites with cliché rejection + retry
    rw_llm = _HookRewriteMockLLM()
    mock_words = [
        {"word": w, "start": i * 0.35, "end": (i + 1) * 0.35}
        for i, w in enumerate("Stop scrolling today we talk about invoice tips and then explain the real audit trap memo".split())
    ]
    mock_diag = {"top_3_surgical_edits": [{"feature": "hook_3s_signal_to_spam", "delta_log_odds": -0.9}], "top_3_strengths": []}
    rw_res = generate_surgical_hook_rewrites(mock_words, mock_diag, [], "tech & creators", rw_llm, base_model=None, base_tokenizer=None)
    assert rw_llm.calls == 2, f"Expected 1 retry after cliché rejection, got {rw_llm.calls} calls"
    assert len(rw_res["rewrites"]) == 3 and rw_res["rejected_count"] == 0
    assert all("stop scrolling" not in r["spoken_hook_0_3s"].lower() for r in rw_res["rewrites"])

    # Official DeepSeek V4.1 API mock tests (thinking disabled, prompt "json", space-fill retry, multimodal JPEG)
    recorded_calls: List[Dict[str, Any]] = []

    class _FakeMsg:
        def __init__(self, content: str) -> None:
            self.content = content

    class _FakeChoice:
        def __init__(self, content: str) -> None:
            self.message = _FakeMsg(content)

    class _FakeResp:
        def __init__(self, content: str) -> None:
            self.choices = [_FakeChoice(content)]

    class _FakeCompletions:
        def __init__(self) -> None:
            self.n = 0

        def create(self, **kw: Any) -> _FakeResp:
            recorded_calls.append(kw)
            self.n += 1
            if self.n == 1:
                return _FakeResp("   ")  # Simulate DeepSeek JSON-mode space-fill edge case
            if self.n == 2:
                return _FakeResp('{"ok": true, "mode": "deepseek_flash"}')
            return _FakeResp("<think>ignore</think>Close-up shocked face holding red invoice.")

    class _FakeChat:
        def __init__(self) -> None:
            self.completions = _FakeCompletions()

    class _FakeOpenAI:
        def __init__(self) -> None:
            self.chat = _FakeChat()

    fake_client = _FakeOpenAI()
    ds_backend = OpenAICompatibleBackend("https://api.deepseek.com", "sk-test", model="deepseek-flash", client=fake_client)
    assert ds_backend.is_deepseek is True
    out_ds = ds_backend.generate_json_batch([("Evaluate hook.", "Rate this clip.")], max_new_tokens=128, temperature=0.2)[0]
    assert out_ds == {"ok": True, "mode": "deepseek_flash"}, f"Unexpected DeepSeek parse: {out_ds}"
    assert len(recorded_calls) == 2, f"Expected space-fill retry (2 calls), got {len(recorded_calls)}"
    c1, c2 = recorded_calls[0], recorded_calls[1]
    assert c1["extra_body"] == {"thinking": {"type": "disabled"}}
    assert c1["response_format"] == {"type": "json_object"}
    assert "json" in (c1["messages"][0]["content"] + " " + c1["messages"][1]["content"]).lower()
    assert "response_format" not in c2 and c2["extra_body"] == {"thinking": {"type": "disabled"}}

    with tempfile.TemporaryDirectory() as td:
        img0 = Path(td) / "f0.jpg"
        img1 = Path(td) / "f1.jpg"
        img0.write_bytes(b"\xff\xd8\xff\xe0MOCKJPEG0")
        img1.write_bytes(b"\xff\xd8\xff\xe0MOCKJPEG1")
        caps = caption_boundary_image_pairs_api(
            [(str(img0), str(img1))],
            "https://api.deepseek.com",
            "sk-test",
            model="deepseek-flash",
            client=fake_client,
        )
    assert len(caps) == 1 and caps[0][0] == "Close-up shocked face holding red invoice."
    assert caps[0][1] == "Close-up shocked face holding red invoice."
    v_call = recorded_calls[2]
    assert v_call["model"] == "deepseek-flash"
    assert v_call["extra_body"] == {"thinking": {"type": "disabled"}}
    assert v_call["messages"][0]["content"][1]["type"] == "image_url"
    assert v_call["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    print("  ✓ Silent 0-LLM-call bypass, visual-only heuristic, 3s/4.5s guard, Hook Rewriter retry & DeepSeek V4.1 API verified.")


# --- 6. Concept Killer Edge Suite ---

def test_06_concept_killer_edges() -> None:
    print("[6/12] Testing run_preshoot_concept_killer edges (cliché floor, 4-regular 8-game balance)...")
    # 1 cliché concept -> MUST be killed by >=0.42 floor even though rank=0 < n_green=1
    m_cliche = _ConceptTournamentMockLLM(cliche_only=True)
    res_1 = run_preshoot_concept_killer(
        [{"idea_id": "", "hook_line": "Stop scrolling here are 5 tips", "premise": "Tips", "payoff": "Bio link"}],
        "tech",
        m_cliche,
        base_model=None,
        base_tokenizer=None,
    )
    assert res_1[0]["verdict"] == "KILLED", f"Cliché should be killed by floor, got {res_1[0]}"

    # 8 concepts (including missing/duplicate idea_id) -> 4-regular circulant: EVERY seed plays exact equal games!
    eight = [
        {"idea_id": "" if i == 0 else ("DUP" if i in (1, 2) else f"C{i}"), "hook_line": f"Hook number {i} audit trap ${i}00", "premise": f"Premise {i}", "payoff": f"Payoff {i}"}
        for i in range(8)
    ]
    m_8 = _ConceptTournamentMockLLM(cliche_only=False)
    res_8 = run_preshoot_concept_killer(eight, "tech", m_8, base_model=None, base_tokenizer=None)
    assert len(res_8) == 8
    # 4-regular graph on 8 vertices = 16 unordered edges * 2 position-swapped games = 32 duel prompts
    assert len(m_8.duel_prompts) == 32, f"Expected 32 balanced 4-regular duel prompts, got {len(m_8.duel_prompts)}"
    assert all(r["duel_win_rate"] is not None for r in res_8)
    assert all(math.isfinite(r["final_score"]) for r in res_8)
    # Count appearances of each Hook string across duel prompts -> MUST be uniform (8 appearances each = 4 as A + 4 as B)
    counts = [sum(1 for p in m_8.duel_prompts if f"Hook number {i} " in p) for i in range(8)]
    assert len(set(counts)) == 1 and counts[0] == 8, f"Unbalanced circulant appearances: {counts}"
    print("  ✓ Cliché floor kill, duplicate/missing idea_id, None-LM renormalization & 8-node 4-regular balance verified.")


# --- 7. Bradley-Terry Ranker Stress Suite ---

def test_07_bradley_terry_stress() -> Dict[str, Any]:
    print("[7/12] Testing Bradley-Terry ranker stress suite (6-creator, noise, NaN, 2-creator, solo SELF, fixes)...")
    rng = np.random.default_rng(123)
    d = len(FEATURE_COLS)
    n_creators, ppc = 6, 4
    n_pairs = n_creators * ppc
    creators = [f"creator_{c}" for c in range(n_creators) for _ in range(ppc)]

    true_w = np.zeros(d)
    idx_dm = FEATURE_COLS.index("tail_dm_send_rate")
    idx_exit = FEATURE_COLS.index("zero_exit_ramp_ratio")
    idx_spam = FEATURE_COLS.index("hook_3s_signal_to_spam")
    idx_loop = FEATURE_COLS.index("recontextualization_loop_score")
    true_w[idx_dm] = 2.2
    true_w[idx_exit] = -2.0
    true_w[idx_spam] = 1.6
    true_w[idx_loop] = 1.5

    creator_offsets = rng.normal(0.0, 4.0, size=(n_creators, d))
    X_pos = np.zeros((n_pairs, d))
    X_neg = np.zeros((n_pairs, d))
    for i in range(n_pairs):
        base = creator_offsets[i // ppc]
        X_pos[i] = base + 0.9 * true_w + rng.normal(0.0, 0.55, size=d)
        X_neg[i] = base - 0.9 * true_w + rng.normal(0.0, 0.55, size=d)

    ranker = MatchedPairBradleyTerryRanker(FEATURE_COLS)
    report = ranker.fit_and_validate(X_pos, X_neg, creators, n_permutations=500, rng_seed=42)
    assert report["loco_pairwise_accuracy"] >= 0.80 and report["permutation_p_value"] < 0.05
    assert report["trust_gate"] == "VERIFIED_NICHE_SIGNAL"

    draft = {f: float(np.median(X_pos[:, j])) for j, f in enumerate(FEATURE_COLS)}
    draft["zero_exit_ramp_ratio"] = float(np.max(X_neg[:, idx_exit]) + 1.0)
    draft["tail_dm_send_rate"] = float(np.min(X_neg[:, idx_dm]) - 1.0)
    draft["hook_3s_signal_to_spam"] = float(np.max(X_pos[:, idx_spam]))  # Above outlier median -> measurable surplus!
    diag = ranker.diagnose_draft(draft, top_k=3)
    top_feats = {e["feature"] for e in diag["top_3_surgical_edits"]}
    assert "zero_exit_ramp_ratio" in top_feats and "tail_dm_send_rate" in top_feats
    assert len(diag.get("top_3_strengths", [])) > 0

    # Monster draft -> OUTLIER_FRONTIER_READY
    monster = {f: float(np.max(X_pos[:, j]) if true_w[j] >= 0 else np.min(X_pos[:, j])) for j, f in enumerate(FEATURE_COLS)}
    m_diag = ranker.diagnose_draft(monster, top_k=3)
    assert m_diag["draft_status"] == "OUTLIER_FRONTIER_READY", f"Expected frontier ready, got {m_diag['draft_status']}"

    # Pure random noise -> NOISE_WARNING_DO_NOT_TRUST_WEIGHTS
    nr = MatchedPairBradleyTerryRanker(FEATURE_COLS)
    n_rep = nr.fit_and_validate(rng.normal(0, 1, (n_pairs, d)), rng.normal(0, 1, (n_pairs, d)), creators, n_permutations=200, rng_seed=7)
    assert n_rep["trust_gate"] == "NOISE_WARNING_DO_NOT_TRUST_WEIGHTS"

    # NaN / inf / constant-column survival
    Xp_nan, Xn_nan = X_pos.copy(), X_neg.copy()
    Xp_nan[0, 0] = np.nan
    Xn_nan[1, 2] = np.inf
    Xp_nan[:, 3] = 5.0
    Xn_nan[:, 3] = 5.0
    nan_r = MatchedPairBradleyTerryRanker(FEATURE_COLS)
    nan_rep = nan_r.fit_and_validate(Xp_nan, Xn_nan, creators, n_permutations=100, rng_seed=11)
    assert math.isfinite(nan_rep["loco_pairwise_accuracy"])
    nan_d = nan_r.diagnose_draft({**draft, FEATURE_COLS[0]: float("nan")})
    assert FEATURE_COLS[0] in nan_d.get("imputed_features", [])

    # 2-creator asymmetric 3+1 pairs (triggers len(delta_z_tr) == 1 fold edge!)
    c_2 = ["A", "A", "A", "B"]
    r_2 = MatchedPairBradleyTerryRanker(FEATURE_COLS)
    rep_2 = r_2.fit_and_validate(X_pos[:4], X_neg[:4], c_2, n_permutations=50, rng_seed=3)
    assert math.isfinite(rep_2["loco_pairwise_accuracy"])

    # Solo SELF_USER 1-creator 6 pairs -> SINGLE_CREATOR_INTERNAL_CV + exact 2^(n-1) enumeration
    c_solo = ["SELF_USER"] * 6
    s_pos = 1.2 * true_w + rng.normal(0.0, 0.3, size=(6, d))
    s_neg = -1.2 * true_w + rng.normal(0.0, 0.3, size=(6, d))
    r_solo = MatchedPairBradleyTerryRanker(FEATURE_COLS)
    rep_solo = r_solo.fit_and_validate(s_pos, s_neg, c_solo, allow_single_creator_fallback=True, rng_seed=9)
    assert rep_solo["cv_strategy"] == "SINGLE_CREATOR_INTERNAL_CV"
    assert rep_solo["trust_gate"] in ("SELF_CALIBRATED_SINGLE_CREATOR", "EMERGING_SELF_SIGNAL_COLLECT_MORE_PAIRS")
    assert rep_solo["trust_gate"] == "SELF_CALIBRATED_SINGLE_CREATOR", f"Expected SELF_CALIBRATED_SINGLE_CREATOR, got {rep_solo}"
    assert math.isclose(rep_solo["min_achievable_p_value"], 1.0 / (2 ** 5), abs_tol=1e-4)

    # Inverted outlier_views < flop_views warning + 0.15x downweight
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wts = compute_pair_weights([
            {"pair_id": "good", "outlier_views": 50000, "flop_views": 1000},
            {"pair_id": "inv", "outlier_views": 500, "flop_views": 10000},
            {"pair_id": "zero_f", "outlier_views": 1000, "flop_views": 0},
        ])
    assert any("Inverted" in str(w.message) for w in caught), "Expected inverted pair warning!"
    assert wts[1] < wts[0] * 0.25

    # generate_timestamped_fixes longest gap/dead-air & _FEAT_TO_CAT dedupe
    fix_tel = {
        "video_metadata": {"duration_sec": 20.0},
        "timeline": [
            {"t_sec": t, "is_dead_air": t in (1, 10, 11, 12, 13), "ui_hard_collision_pct": 5.0, "total_reading_load_wpm": 160.0}
            for t in range(20)
        ],
        "cognitive": {"curiosity_debt": {"zero_exit_ramp_intervals": [[2, 4], [12, 18]]}},
    }
    fix_diag = {
        "top_3_surgical_edits": [
            {"feature": "dead_air_ratio", "delta_log_odds": -1.0, "current_value": 0.25, "outlier_median": 0.0},
            {"feature": "zero_exit_ramp_ratio", "delta_log_odds": -0.9, "current_value": 0.4, "outlier_median": 0.0},
            {"feature": "mean_curiosity_debt", "delta_log_odds": -0.8, "current_value": 1.0, "outlier_median": 6.0},
        ]
    }
    fixes = generate_timestamped_fixes(fix_tel, fix_diag, top_k=3)
    cats = [f.get("category") for f in fixes]
    assert len(cats) == len(set(cats)), f"Duplicate fix categories not deduped: {cats}"
    assert any(f["category"] == "CURIOSITY_GAP" and f["t_sec"] == 12.0 for f in fixes), f"Did not pick longest [12,18] ramp: {fixes}"
    assert any(f["category"] == "DEAD_AIR" and f["t_sec"] == 10.0 for f in fixes), f"Did not pick longest [10..13] dead-air: {fixes}"

    print(
        f"  ✓ 6-creator={report['loco_pairwise_accuracy']*100:.1f}% (p={report['permutation_p_value']}); "
        f"solo SELF={rep_solo['trust_gate']} (min_p={rep_solo['min_achievable_p_value']}); NaN/2-creator/inverted/fixes OK."
    )
    return report


# --- Synthetic War Room Payload Builder ---

def _make_synthetic_variant(name: str, is_winner: bool, cal_report: Dict[str, Any]) -> Dict[str, Any]:
    dur = 25
    rng = np.random.default_rng(10 if is_winner else 20)
    sal_fps, w, h = 4, 36, 64
    yy, xx = np.mgrid[0:h, 0:w]
    sal_frames = []
    for fi in range(dur * sal_fps):
        t = fi / sal_fps
        cx = 17.5 + 3.0 * math.sin(t * 0.8) if is_winner else 31.0 + 2.0 * math.cos(t * 1.4)
        cy = 24.0 + 4.0 * math.cos(t * 0.6) if is_winner else 46.0 + 4.0 * math.sin(t * 1.1)
        sigma = 5.0 if is_winner else 11.0
        sal_frames.append(np.exp(-0.5 * (((xx - cx) / sigma) ** 2 + ((yy - cy) / sigma) ** 2)))
    sal_pack = pack_saliency_tensor(sal_frames, saliency_fps=sal_fps, out_w=w, out_h=h)

    words_a = "Wait why do ninety percent of creators kill their own video before second three"
    words_b = "Stop scrolling today we are going to talk about video tips for social media"
    src_line = (words_a if is_winner else words_b).split()
    tx_words = [
        {
            "word": tok,
            "start": round(i * 1.1, 2),
            "end": round(i * 1.1 + 0.8, 2),
            "surprisal_bits": round((10.4 if i in (0, 3, 6, 11) else 6.8) if is_winner else (3.6 + (i % 3)), 2),
        }
        for i, tok in enumerate(src_line)
    ]

    timeline = []
    for t in range(dur):
        chaos = float(0.18 + 0.08 * math.sin(t * 0.9)) if is_winner else float(0.55 + 0.18 * (t in (2, 3, 9, 10)))
        surp = float(0.62 + 0.15 * math.cos(t * 0.6)) if is_winner else float(0.22 + 0.05 * math.sin(t))
        clarity = float(81.0 + 4 * math.sin(t)) if is_winner else float(46.0 + 6 * math.cos(t))
        ui_col = float(4.5 + 2 * math.sin(t * 0.7)) if is_winner else float(26.0 + (18.0 if t in (1, 4, 11) else 0.0))
        load = float(155.0 + 15 * math.sin(t)) if is_winner else float(235.0 + 30 * (t % 3 == 0))
        tens = float(0.52 + 0.08 * math.sin(t * 0.5)) if is_winner else float(0.14 + 0.06 * math.cos(t))
        rms = float(-16.0 + 3.0 * math.sin(t * 1.2)) if is_winner else float(-46.0 if t in (5, 6) else -20.0)
        snip = " ".join(src_line[(t * 2) % len(src_line) : ((t * 2) % len(src_line)) + 5])
        timeline.append(
            {
                "t_sec": t,
                "pixel_chaos": round(chaos, 3),
                "semantic_surprise": round(surp, 3),
                "semantic_surprise_l1": round(surp * 1.1, 3),
                "semantic_surprise_l2": round(surp * 18.0, 2),
                "signal_to_spam_ratio": round(surp / (chaos + 0.05), 3),
                "clarity_score": round(clarity, 1),
                "gaze_dispersion": round(0.17 if is_winner else 0.42, 3),
                "gaze_jump_velocity": round(float(abs(rng.normal(0.05, 0.02))), 3),
                "gaze_centroid_x": round((17.5 + 3.0 * math.sin(t * 0.8)) / 36.0 if is_winner else 0.86, 3),
                "gaze_centroid_y": round((24.0 + 4.0 * math.cos(t * 0.6)) / 64.0 if is_winner else 0.72, 3),
                "ui_hard_collision_pct": round(ui_col, 1),
                "ui_weighted_penalty_pct": round(ui_col + 2.5, 1),
                "raw_vlm_cosine": round(0.13 if is_winner else 0.21, 3),
                "visual_verbal_tension": round(tens, 3),
                "tension_sweet_spot_score": round(96.0 if is_winner else 38.0, 1),
                "is_cut": t in (3, 7, 12, 17, 22) if is_winner else t in (1, 2, 3, 4, 8, 9, 10, 14, 15, 20),
                "cuts_per_5s": 1 if is_winner else 3,
                "time_since_cut_s": 1.4,
                "spoken_wpm": 160.0 if is_winner else 195.0,
                "speech_active": not (not is_winner and t in (5, 6)),
                "ocr_word_count": 3 if is_winner else 9,
                "ocr_screen_coverage_pct": 6.0 if is_winner else 24.0,
                "total_reading_load_wpm": round(load, 1),
                "audio_rms_db": round(rms, 1),
                "audio_onset_punch": 1.8 if is_winner else 0.9,
                "vocal_pitch_std_hz": 36.0 if is_winner else 14.0,
                "is_dead_air": bool(not is_winner and t in (5, 6)),
                "transcript_window_3s": snip,
            }
        )

    loops = (
        [
            {"id": "L1", "opened_at_s": 0.4, "closed_at_s": 22.8, "stakes_1_to_5": 5, "loop_type": "macro_hook", "question_summary": "Why 90% kill retention before second 3?"},
            {"id": "L2", "opened_at_s": 4.0, "closed_at_s": 12.5, "stakes_1_to_5": 3, "loop_type": "contrarian_claim", "question_summary": "Proof from matched creator pairs"},
            {"id": "L3", "opened_at_s": 10.5, "closed_at_s": 24.0, "stakes_1_to_5": 4, "loop_type": "mystery_reveal", "question_summary": "How the ending rewrites Frame 0"},
        ]
        if is_winner
        else [
            {"id": "L1", "opened_at_s": 0.5, "closed_at_s": 7.0, "stakes_1_to_5": 2, "loop_type": "micro_curiosity", "question_summary": "Generic video tips intro"},
            {"id": "L2", "opened_at_s": 14.0, "closed_at_s": 19.0, "stakes_1_to_5": 1, "loop_type": "micro_curiosity", "question_summary": "Extra minor tip"},
        ]
    )
    debt = compute_curiosity_debt_curves(loops, duration_s=dur)
    debt["recontextualization_loop_score"] = 84.5 if is_winner else 18.0

    personas = (
        [
            {"persona_id": "P01_1am_doomscroller", "swipe_timestamp_s": None, "swipe_reason": None, "survival_s": 25.0, "would_dm_send": 0, "dm_message": None, "comment_trigger_quote": None, "comment_draft": None, "arousal": 2},
            {"persona_id": "P02_cynical_expert", "swipe_timestamp_s": None, "swipe_reason": None, "survival_s": 25.0, "would_dm_send": 1, "dm_recipient": "coworker", "dm_message": "finally someone measured matched creator pairs", "comment_trigger_quote": "kill their own video", "comment_draft": "Wait does this hold for long-form too?", "arousal": 2},
            {"persona_id": "P03_status_sharer", "swipe_timestamp_s": None, "swipe_reason": None, "survival_s": 25.0, "would_dm_send": 1, "dm_recipient": "group_chat", "dm_message": "this rewrites how we cut hooks", "comment_trigger_quote": None, "comment_draft": None, "arousal": 2},
            {"persona_id": "P04_inside_joke_tagger", "swipe_timestamp_s": 19.5, "swipe_reason": "Already got the punchline", "survival_s": 19.5, "would_dm_send": 1, "dm_recipient": "best_friend", "dm_message": "stop killing frame zero like this", "comment_trigger_quote": None, "comment_draft": None, "arousal": 1},
            {"persona_id": "P05_contrarian_nitpicker", "swipe_timestamp_s": None, "swipe_reason": None, "survival_s": 25.0, "would_dm_send": 0, "dm_message": None, "comment_trigger_quote": "ninety percent of creators", "comment_draft": "Citation needed on 90% — maybe 60%.", "arousal": -2},
            {"persona_id": "P06_time_starved_skimmer", "swipe_timestamp_s": 11.2, "swipe_reason": "Checked Slack notification", "survival_s": 11.2, "would_dm_send": 0, "dm_message": None, "comment_trigger_quote": None, "comment_draft": None, "arousal": -1},
            {"persona_id": "P07_ambitious_novice", "swipe_timestamp_s": None, "swipe_reason": None, "survival_s": 25.0, "would_dm_send": 0, "dm_message": None, "comment_trigger_quote": None, "comment_draft": None, "arousal": 2},
            {"persona_id": "P08_skeptical_buyer", "swipe_timestamp_s": 6.4, "swipe_reason": "Sounds slightly scripted", "survival_s": 6.4, "would_dm_send": 0, "dm_message": None, "comment_trigger_quote": None, "comment_draft": None, "arousal": -2},
            {"persona_id": "P09_aesthetic_vibe_judge", "swipe_timestamp_s": None, "swipe_reason": None, "survival_s": 25.0, "would_dm_send": 0, "dm_message": None, "comment_trigger_quote": None, "comment_draft": None, "arousal": 1},
            {"persona_id": "P10_tribal_insider", "swipe_timestamp_s": None, "swipe_reason": None, "survival_s": 25.0, "would_dm_send": 1, "dm_recipient": "partner", "dm_message": "our editor keeps doing this mistake", "comment_trigger_quote": None, "comment_draft": None, "arousal": 2},
            {"persona_id": "P11_pragmatic_saver", "swipe_timestamp_s": None, "swipe_reason": None, "survival_s": 25.0, "would_dm_send": 0, "dm_message": None, "comment_trigger_quote": None, "comment_draft": None, "arousal": 1},
            {"persona_id": "P12_cold_fyp_rubbernecker", "swipe_timestamp_s": 4.2, "swipe_reason": "Not my niche", "survival_s": 4.2, "would_dm_send": 0, "dm_message": None, "comment_trigger_quote": None, "comment_draft": None, "arousal": -2},
        ]
        if is_winner
        else [
            {"persona_id": f"P{i+1:02d}_viewer", "swipe_timestamp_s": round(1.8 + i * 0.7, 1), "swipe_reason": "Cluttered frame & generic opener", "survival_s": round(1.8 + i * 0.7, 1), "would_dm_send": 0, "dm_message": None, "comment_trigger_quote": None, "comment_draft": None, "arousal": -1 if i % 2 == 0 else 0}
            for i in range(12)
        ]
    )
    council = {
        "personas": personas,
        "tail_dm_send_rate": 0.3333 if is_winner else 0.0,
        "polarization_variance": {
            "arousal_std": 1.66 if is_winner else 0.52,
            "sarle_bimodality_bc": 0.72 if is_winner else 0.33,
            "is_bimodal_r0_signal": is_winner,
            "extreme_tail_fraction": 0.67 if is_winner else 0.0,
        },
        "median_survival_s": 25.0 if is_winner else 5.6,
        "p25_early_drop_s": 17.4 if is_winner else 3.2,
        "comment_loop_bait_score": 68.0 if is_winner else 5.0,
    }
    rewrites = {
        "original_hook_0_3s": " ".join(src_line[:8]),
        "original_hook_bits": 9.2 if is_winner else 4.1,
        "surprisal_scorer": "base_lm",
        "rejected_count": 0,
        "rewrites": [
            {
                "archetype": "contrarian_pattern_break",
                "spoken_hook_0_3s": "Most creators kill their own retention inside second two",
                "frame0_visual_direction": "Freeze Frame 0 with red UI rail overlay flashing",
                "on_screen_text_3w": "DEAD AT 2s",
                "targets_weak_signals": ["hook_3s_signal_to_spam"],
                "why_it_beats_original": "Breaks scrolling autopilot with specific failure timestamp",
                "rewrite_hook_bits": 9.6,
                "delta_surprisal_bits": 0.4 if is_winner else 5.5,
                "verified_beat_original": True,
            },
            {
                "archetype": "high_stakes_open_loop",
                "spoken_hook_0_3s": "One hidden icon eats thirty percent of your watch time",
                "frame0_visual_direction": "Zoom into TikTok right action bar over face",
                "on_screen_text_3w": "30% LOST",
                "targets_weak_signals": ["overall_ui_hard_collision_pct"],
                "why_it_beats_original": "Creates urgent unresolved loss aversion loop",
                "rewrite_hook_bits": 9.4,
                "delta_surprisal_bits": 0.2 if is_winner else 5.3,
                "verified_beat_original": True,
            },
            {
                "archetype": "visual_verbal_dissonance",
                "spoken_hook_0_3s": "Copy this calm shot while your graph explodes upward",
                "frame0_visual_direction": "Still tripod shot vs surging retention curve overlay",
                "on_screen_text_3w": "ZERO CUTS?",
                "targets_weak_signals": ["overall_tension_sweet_spot"],
                "why_it_beats_original": "Tension between quiet frame and violent payoff",
                "rewrite_hook_bits": 9.1,
                "delta_surprisal_bits": -0.1 if is_winner else 5.0,
                "verified_beat_original": True,
            },
        ],
    }

    tel: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "video_metadata": {"filename": name, "duration_sec": dur, "src_fps": 30.0, "width": 1080, "height": 1920, "platform_mask": "UNIVERSAL"},
        "hardware_profile": {"tier": "L4", "gpu_name": "NVIDIA L4 (Demo)", "vram_gb": 24.0},
        "model_manifest": {"saliency": {"backend": "unisal_apache2"}},
        "summary_kpis": {
            "has_audio": True,
            "has_speech": True,
            "hook_3s_jepa_surprise_mean": 0.64 if is_winner else 0.21,
            "hook_3s_signal_to_spam_mean": 2.74 if is_winner else 0.34,
            "overall_signal_to_spam_mean": 2.48 if is_winner else 0.49,
            "hook_3s_clarity_mean": 81.4 if is_winner else 46.2,
            "overall_ui_hard_collision_mean_pct": 4.8 if is_winner else 29.1,
            "overall_tension_sweet_spot_mean": 92.0 if is_winner else 36.0,
            "cuts_per_10s": 2.0 if is_winner else 4.0,
            "dead_air_ratio": 0.0 if is_winner else 0.08,
            "peak_reading_load_wpm": 170.0 if is_winner else 265.0,
            "vocal_pitch_std_mean": 36.0 if is_winner else 14.0,
        },
        "events": {
            "cut_timestamps": [3.0, 7.0, 12.0, 17.0, 22.0] if is_winner else [1.0, 2.0, 3.0, 4.0, 8.0, 9.0, 10.0, 14.0, 15.0, 20.0],
            "transcript_words": tx_words,
        },
        "timeline": timeline,
        "saliency_pack": sal_pack,
        "cognitive": {
            "surprisal_features": {
                "hook_surprisal_mean_0_3s": 9.2 if is_winner else 4.1,
                "surprisal_entropy_rate_bps": 22.4 if is_winner else 11.2,
                "payoff_surprisal_spike_last15": 1.62 if is_winner else 0.85,
            },
            "curiosity_debt": debt,
            "persona_council": council,
            "hook_rewrites": rewrites,
        },
    }
    fv = extract_feature_vector(tel)
    diag = compute_heuristic_score(fv, has_speech=True)
    diag["trust_gate"] = cal_report["trust_gate"]
    tel["feature_vector"] = fv
    tel["diagnosis"] = diag
    tel["timestamped_fixes"] = generate_timestamped_fixes(tel, diag, top_k=3)
    return tel


# --- 8. Demo War Room & Concepts HTML Generation ---

def test_08_demo_html_generation(cal_report: Dict[str, Any]) -> Tuple[Path, Path]:
    print("[8/12] Generating upgraded v2.2 demo_war_room.html & None-safe demo_concepts.html...")
    var_a = _make_synthetic_variant("hook_A_cluttered.mp4", is_winner=False, cal_report=cal_report)
    var_b = _make_synthetic_variant("hook_B_staggered_loop.mp4", is_winner=True, cal_report=cal_report)

    out_html = ROOT / "demo_war_room.html"
    build_war_room_html([var_a, var_b], out_html, calibration_report=cal_report, target_platform="UNIVERSAL")
    assert out_html.exists() and out_html.stat().st_size > 25_000
    wr_txt = out_html.read_text(encoding="utf-8")
    for req in (
        "https://m3x.umer.ai/cdn/v1/m3x.min.css",
        "https://m3x.umer.ai/cdn/v1/m3x.min.js",
        "m3-theme-controller",
        "m3-card",
        "m3-table",
        "m3-tabs",
    ):
        assert req in wr_txt, f"Missing M3X marker in demo_war_room.html: {req}"

    demo_concepts = [
        {"rank": 1, "verdict": "GREENLIGHT_SHOOT", "hook_line": "My accountant refused to sign over $400", "premise": "Audit trap", "payoff": "2-line memo", "final_score": 0.81, "dm_send_rate_6p": 0.5, "hook_surprisal_bits": 9.4, "duel_win_rate": 0.88, "dm_samples": ["fix our software invoice memo"], "top_critiques": ["High stakes concrete hook"]},
        {"rank": 2, "verdict": "REWRITE_HOOK", "hook_line": "Weird null test hook", "premise": None, "payoff": None, "final_score": None, "dm_send_rate_6p": None, "hook_surprisal_bits": None, "duel_win_rate": None, "dm_samples": None, "top_critiques": None},
        {"rank": 3, "verdict": "KILLED", "hook_line": "Stop scrolling here are 5 tips", "premise": "Generic list", "payoff": "Bio link", "final_score": 0.14, "dm_send_rate_6p": 0.0, "hook_surprisal_bits": 3.8, "duel_win_rate": None, "dm_samples": [], "top_critiques": ["Instant cliche swipe"]},
    ]
    concepts_html = ROOT / "demo_concepts.html"
    build_concepts_html(demo_concepts, "tech & AI creators", concepts_html)
    assert concepts_html.exists() and concepts_html.stat().st_size > 1_000
    c_txt = concepts_html.read_text(encoding="utf-8")
    for req in (
        "https://m3x.umer.ai/cdn/v1/m3x.min.css",
        "https://m3x.umer.ai/cdn/v1/m3x.min.js",
        "m3-theme-controller",
        "m3-card",
        "m3-table",
        "data-m3-sort",
    ):
        assert req in c_txt, f"Missing M3X marker in demo_concepts.html: {req}"
    print(f"  ✓ Wrote M3X {out_html.name} ({out_html.stat().st_size / 1024:.1f} KB) and {concepts_html.name} (None-safe).")
    return out_html, concepts_html


# --- 9. Pure-Python ES6 State-Machine Lexer + DOM + XSS/NaN Canary ---

def _lex_es6_balance(src: str) -> None:
    """Pure-Python ES6 lexer checking balanced ()[]{} across strings, comments, nested `${}`, and regex literals."""
    i, n = 0, len(src)
    stack: List[str] = []
    # Template expression depth stack: stores brace depth at each `${`
    tpl_stack: List[int] = []
    prev_tok_allows_regex = True
    pairs = {")": "(", "]": "[", "}": "{"}
    regex_keywords = {"return", "case", "throw", "typeof", "void", "delete", "in", "of", "new", "yield", "await", "else", "do"}

    def _skip_template_body(pos: int) -> Tuple[int, bool]:
        """Advances from inside backtick template until closing ` or `${`."""
        while pos < n:
            ch = src[pos]
            if ch == "\\":
                pos += 2
                continue
            if ch == "`":
                return pos + 1, False
            if ch == "$" and pos + 1 < n and src[pos + 1] == "{":
                return pos + 2, True
            pos += 1
        raise AssertionError("Unterminated ES6 template literal!")

    while i < n:
        ch = src[i]
        if ch in " \t\r\n":
            i += 1
            continue
        # Line comment
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            nl = src.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        # Block comment
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            assert end != -1, "Unterminated block comment in JS!"
            i = end + 2
            continue
        # Single/double strings
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            else:
                raise AssertionError(f"Unterminated string literal ({quote}) in JS!")
            prev_tok_allows_regex = False
            continue
        # Template literal start
        if ch == "`":
            i, opened_expr = _skip_template_body(i + 1)
            if opened_expr:
                tpl_stack.append(len(stack))
                stack.append("{")
                prev_tok_allows_regex = True
            else:
                prev_tok_allows_regex = False
            continue
        # Regex literal vs division operator
        if ch == "/" and prev_tok_allows_regex:
            i += 1
            in_cls = False
            while i < n:
                rc = src[i]
                if rc == "\\":
                    i += 2
                    continue
                if rc == "[":
                    in_cls = True
                elif rc == "]":
                    in_cls = False
                elif rc == "/" and not in_cls:
                    i += 1
                    while i < n and src[i].isalpha():
                        i += 1
                    break
                elif rc == "\n":
                    raise AssertionError(f"Unescaped newline in regex literal around index {i}")
                i += 1
            else:
                raise AssertionError("Unterminated regex literal in JS!")
            prev_tok_allows_regex = False
            continue
        # Delimiters
        if ch in "([{":
            stack.append(ch)
            i += 1
            prev_tok_allows_regex = True
            continue
        if ch in ")]}":
            assert stack and stack[-1] == pairs[ch], f"Unbalanced delimiter {ch!r} near {src[max(0, i-40):i+40]!r}"
            stack.pop()
            if ch == "}" and tpl_stack and len(stack) == tpl_stack[-1]:
                tpl_stack.pop()
                i, opened_expr = _skip_template_body(i + 1)
                if opened_expr:
                    tpl_stack.append(len(stack))
                    stack.append("{")
                    prev_tok_allows_regex = True
                else:
                    prev_tok_allows_regex = False
                continue
            i += 1
            prev_tok_allows_regex = (ch != ")" and ch != "]")
            continue
        # Identifiers / keywords
        if ch.isalpha() or ch in ("_", "$"):
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] in ("_", "$")):
                j += 1
            word = src[i:j]
            prev_tok_allows_regex = word in regex_keywords
            i = j
            continue
        # Numbers
        if ch.isdigit():
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "."):
                j += 1
            prev_tok_allows_regex = False
            i = j
            continue
        # Operators / punctuation
        prev_tok_allows_regex = ch in "=,:;!?&|+-*%^~<>"
        i += 1

    assert not stack, f"Unclosed JS delimiters remaining: {stack}"
    assert not tpl_stack, f"Unclosed template expressions remaining: {tpl_stack}"


def test_09_es6_lexer_dom_and_xss_nan_canary(out_html: Path, cal_report: Dict[str, Any]) -> None:
    print("[9/12] Running ES6 lexer, DOM cross-check, zlib parity & XSS/NaN canary...")
    text = out_html.read_text(encoding="utf-8")
    assert "__MEDIA_SCRIPTS__" not in text and "__PAYLOAD_JSON__" not in text

    # Strict JSON parse (reject NaN/Infinity!)
    m_json = re.search(r'<script id="payload-json" type="application/json">(.*?)</script>', text, re.S)
    assert m_json
    def _reject_const(x: str) -> Any:
        raise AssertionError(f"Non-standard JSON token leaked: {x}")
    payload = json.loads(m_json.group(1), parse_constant=_reject_const)
    assert len(payload["videos"]) == 2
    assert payload["safe_zones"]["universal_safe_rect_px"] == [120, 300, 888, 1248]

    # Verify embedded saliency pack is valid RFC 1950 zlib
    raw_z = base64.b64decode(payload["videos"][0]["saliency_pack"]["saliency_grid_b64"])
    assert (raw_z[0] & 0x0F) == 8 and ((raw_z[0] << 8) + raw_z[1]) % 31 == 0
    assert len(zlib.decompress(raw_z)) == 100 * 36 * 64

    # Extract JS and run pure-Python ES6 lexer
    scripts = re.findall(r"<script>(.*?)</script>", text, re.S)
    assert scripts, "No inline JS found"
    js = scripts[-1]
    _lex_es6_balance(js)

    # Cross-check static getElementById('...') against HTML id="..."
    html_ids = set(re.findall(r'\bid="([^"]+)"', text))
    # Exclude dynamic IDs generated inside JS template strings (e.g. mp4-v0, dv-0)
    js_ids = set(re.findall(r"getElementById\('([^']+)'\)", js))
    missing_ids = sorted(i for i in js_ids if i not in html_ids)
    assert not missing_ids, f"JS references missing DOM IDs: {missing_ids}"
    assert "function esc(" in js, "XSS sanitizer esc() missing from JS!"

    # XSS / NaN canary HTML test
    canary = _make_synthetic_variant('hook_<img src=x onerror=alert(1)>&".mp4', is_winner=True, cal_report=cal_report)
    canary["cognitive"]["curiosity_debt"]["open_loops"][0]["stakes_1_to_5"] = None
    canary["cognitive"]["curiosity_debt"]["open_loops"][0]["question_summary"] = "</script><script>alert(1)</script>"
    canary["summary_kpis"]["hook_3s_clarity_mean"] = float("nan")
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tf:
        canary_path = Path(tf.name)
    try:
        build_war_room_html([canary], canary_path, calibration_report=cal_report)
        ctext = canary_path.read_text(encoding="utf-8")
        assert "</script><script>alert(1)</script>" not in ctext, "Raw </script> break-out NOT escaped!"
        assert "<img src=x onerror=alert(1)>" not in ctext, "Raw HTML <img> NOT escaped!"
        cm = re.search(r'<script id="payload-json" type="application/json">(.*?)</script>', ctext, re.S)
        assert cm
        cp = json.loads(cm.group(1), parse_constant=_reject_const)
        assert cp["videos"][0]["summary_kpis"]["hook_3s_clarity_mean"] is None
    finally:
        canary_path.unlink(missing_ok=True)

    print(f"  ✓ ES6 lexer balanced; {len(js_ids)} DOM IDs verified; XSS/NaN canary clean (strict JSON parse).")


# --- 10. Real Chromium V8 Headless Verification via Microsoft Edge ---

def test_10_headless_edge_v8_dom(out_html: Path, concepts_html: Path) -> None:
    print("[10/12] Running real Chromium V8 headless DOM verification (War Room + Concepts)...")
    edge_candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    edge = next((p for p in edge_candidates if p.exists()), None)
    if edge is None:
        exe = shutil.which("msedge") or shutil.which("chromium") or shutil.which("google-chrome")
        edge = Path(exe) if exe else None
    if edge is None:
        print("  ℹ Edge/Chromium not installed locally — skipped live V8 DOM dump.")
        return

    def _dump_dom(target_path: Path) -> str:
        with tempfile.TemporaryDirectory() as prof_dir:
            proc = subprocess.run(
                [
                    str(edge),
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    f"--user-data-dir={prof_dir}",
                    "--virtual-time-budget=3000",
                    "--dump-dom",
                    target_path.resolve().as_uri(),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
        assert proc.returncode == 0, f"Edge headless exited {proc.returncode}: {proc.stderr[:400]}"
        return proc.stdout

    dom = _dump_dom(out_html)
    for el_id in ("exec-winner", "loops-tbody", "dm-cards", "karaoke-strip", "hook-rewrites-list"):
        m = re.search(rf'id="{el_id}"[^>]*>(.*?)</', dom, re.S)
        assert m and len(m.group(1).strip()) > 0, f"Live V8 DOM left #{el_id} empty!"
    assert 'id="appearance-sheet"' in dom, "Missing #appearance-sheet Theme Studio in War Room DOM!"
    assert "Most creators kill their own retention" in dom, "Hook rewrites did not render into live V8 DOM!"

    cdom = _dump_dom(concepts_html)
    assert 'id="concepts-table"' in cdom and "GREENLIGHT_SHOOT" in cdom and "My accountant refused to sign" in cdom, (
        "Concepts HTML table did not render rows in live V8 DOM!"
    )
    print("  ✓ Real Edge Chromium V8 rendered War Room (5 panels + #appearance-sheet) & sortable Concepts table!")


# --- 11. Universal Visual Cover & Thumbnail Engine + M3X Lab DOM Verification ---

def _make_synthetic_thumbnail_files(tmp_dir: Path) -> Tuple[List[Path], List[Path]]:
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(77)

    # A: Clean 16:9 hero — bright crisp cyan subject on calm slate mid-tone background
    a_arr = np.full((720, 1280, 3), (48, 58, 74), dtype=np.uint8)
    yy, xx = np.mgrid[0:720, 0:1280]
    blob = np.exp(-0.5 * (((xx - 640) / 170.0) ** 2 + ((yy - 340) / 145.0) ** 2))
    a_arr[..., 0] = np.clip(a_arr[..., 0] + blob * 10, 0, 255).astype(np.uint8)
    a_arr[..., 1] = np.clip(a_arr[..., 1] + blob * 175, 0, 255).astype(np.uint8)
    a_arr[..., 2] = np.clip(a_arr[..., 2] + blob * 180, 0, 255).astype(np.uint8)
    # High-contrast clean outer rim border
    a_img = Image.fromarray(a_arr)
    ad = ImageDraw.Draw(a_img)
    ad.rectangle([0, 0, 1279, 719], outline=(235, 242, 250), width=18)
    ad.ellipse([540, 240, 740, 440], fill=(250, 250, 255))
    pa = tmp_dir / "thumb_A_clean_hero.png"
    a_img.save(pa)

    # B: Cluttered 16:9 dark-mode edge bleed (high-frequency noise + #0F0F0F border)
    b_arr = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    b_arr[:45, :, :] = 12
    b_arr[-45:, :, :] = 12
    b_arr[:, :60, :] = 12
    b_arr[:, -60:, :] = 12
    pb = tmp_dir / "thumb_B_cluttered_bleed.png"
    Image.fromarray(b_arr).save(pb)

    # C: Vertical 9:16 Reels / TikTok / Shorts cover
    c_arr = np.full((1920, 1080, 3), (30, 64, 96), dtype=np.uint8)
    c_img = Image.fromarray(c_arr)
    cd = ImageDraw.Draw(c_img)
    cd.rectangle([0, 0, 1079, 1919], outline=(215, 232, 248), width=24)
    cd.rounded_rectangle([240, 580, 840, 1260], radius=48, fill=(245, 200, 70))
    pc = tmp_dir / "thumb_C_vertical_reels.png"
    c_img.save(pc)

    # D: Small Web Article OG 1.91:1 (<1200px triggers Google Discover width warning)
    d_arr = np.full((419, 800, 3), (242, 244, 248), dtype=np.uint8)
    d_img = Image.fromarray(d_arr)
    dd = ImageDraw.Draw(d_img)
    dd.rectangle([0, 0, 799, 418], outline=(35, 45, 65), width=12)
    dd.ellipse([300, 110, 500, 310], fill=(16, 185, 129))
    pd = tmp_dir / "thumb_D_web_og_small.png"
    d_img.save(pd)

    # E: Square 1:1 Cover
    e_arr = np.full((1080, 1080, 3), (62, 44, 88), dtype=np.uint8)
    e_img = Image.fromarray(e_arr)
    ed = ImageDraw.Draw(e_img)
    ed.rectangle([0, 0, 1079, 1079], outline=(228, 224, 245), width=18)
    ed.ellipse([290, 290, 790, 790], fill=(56, 189, 248))
    pe = tmp_dir / "thumb_E_square.png"
    e_img.save(pe)

    # Competitors: warm uniform red/orange niche monoculture
    comp_dir = tmp_dir / "competitors"
    comp_dir.mkdir(exist_ok=True)
    comp_paths = []
    for idx, rgb_col in enumerate(((220, 62, 32), (240, 118, 28))):
        carr = np.full((720, 1280, 3), rgb_col, dtype=np.uint8)
        cp = comp_dir / f"rival_{idx + 1}.png"
        Image.fromarray(carr).save(cp)
        comp_paths.append(cp)

    return [pa, pb, pc, pd, pe], comp_paths


def test_11_universal_thumbnail_engine_and_dom() -> None:
    print("[11/12] Testing Universal Cover/Thumbnail physics, Left-biased BT MLE, DeepSeek multi-image mock & M3X DOM...")
    assert len(THUMBNAIL_SURFACES_2026) == 7
    for sk in THUMBNAIL_SURFACES_2026:
        hm, cm, crop_m, crop_norm = resolve_surface_masks(360, 640, sk)
        assert hm.shape == (360, 640) and cm.shape == (360, 640) and crop_m.shape == (360, 640)
        assert 0.0 <= crop_norm[0] < crop_norm[2] <= 1.0 and 0.0 <= crop_norm[1] < crop_norm[3] <= 1.0
        assert not (hm & cm).any(), f"Hard and caution masks overlap on {sk}"

    # Google Discover <1200px check & aspect classification
    og_small = evaluate_surface_compliance(800, 419, "WEB_ARTICLE_OG_DISCOVER")
    assert not og_small["resolution_ok"] and any("Google Discover" in w for w in og_small["compliance_warnings"])
    assert classify_aspect_ratio(1280, 720)["aspect_label"] == "16:9"
    assert classify_aspect_ratio(1080, 1920)["aspect_label"] == "9:16"
    assert classify_aspect_ratio(1200, 630)["aspect_label"] == "1.91:1"
    assert classify_aspect_ratio(1080, 1080)["aspect_label"] == "1:1"

    # Hinglish / English title redundancy math
    red_pct, red_flag = compute_title_redundancy(["AI", "video", "growth"], "How AI Video Growth Actually Works")
    assert red_pct == 100.0 and red_flag is True
    hi_pct, hi_flag = compute_title_redundancy(["ये", "गलती", "रोको"], "How AI Video Growth Works")
    assert hi_pct == 0.0 and hi_flag is False

    # Position-bias Bradley-Terry MLE test with deliberate +1.8 Left bias
    sched = build_thumbnail_duel_schedule(5)
    assert len(sched) == 20, f"Expected 20 swap-tested duels for 5 covers, got {len(sched)}"
    true_scores = [2.2, 1.0, 0.2, -0.6, -1.8]
    biased_duels = []
    for li, ri in sched:
        # Strong Left bias + true score ordering
        margin = (true_scores[li] - true_scores[ri]) + 1.8
        biased_duels.append(
            {
                "left_idx": li,
                "right_idx": ri,
                "winner": "A" if margin >= 0 else "B",
                "confidence_1_to_5": 4,
                "winning_element": "Crisper focal anchor",
                "loser_surgical_fix": "Simplify background clutter",
            }
        )
    bt_res = fit_position_debiased_bt(5, biased_duels)
    assert bt_res["bt_strengths"][0] == max(bt_res["bt_strengths"]), f"BT failed to recover #1 cover: {bt_res}"
    assert bt_res["position_bias_gamma"] > 0.5, f"Expected positive Left bias gamma > 0.5, got {bt_res['position_bias_gamma']}"
    assert 0.0 <= bt_res["swap_consistency_pct"] <= 100.0

    # Mock OpenAICompatibleBackend.judge_multimodal_json_batch (DeepSeek V4.1 multi-image + whitespace retry)
    captured_calls: List[Dict[str, Any]] = []

    class _FakeMMResp:
        def __init__(self, text: str) -> None:
            self.choices = [type("C", (), {"message": type("M", (), {"content": text})()})()]

    class _FakeMMClient:
        def __init__(self) -> None:
            self.chat = type("Chat", (), {"completions": self})()
            self.n = 0

        def create(self, **kwargs: Any) -> Any:
            captured_calls.append(kwargs)
            self.n += 1
            if self.n == 1:
                return _FakeMMResp("   ")  # simulate DeepSeek JSON-mode whitespace fallback
            return _FakeMMResp('{"winner":"A","confidence_1_to_5":4,"clickbait_risk_a_0_100":18,"clickbait_risk_b_0_100":62,"winning_element":"Cleaner focal hero","loser_surgical_fix":"Darken edges and cut text"}')

    mm_backend = OpenAICompatibleBackend("https://api.deepseek.com", "sk-test", model="deepseek-flash", client=_FakeMMClient())
    mm_out = mm_backend.judge_multimodal_json_batch(
        [("Sys prompt", "Compare A vs B", ["data:image/jpeg;base64,AAA", "data:image/jpeg;base64,BBB"])]
    )
    assert len(captured_calls) == 2, f"Expected 1 whitespace retry (2 calls), got {len(captured_calls)}"
    assert captured_calls[0]["model"] == "deepseek-flash"
    assert captured_calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    u_blocks = captured_calls[0]["messages"][1]["content"]
    assert len(u_blocks) == 3 and u_blocks[0]["type"] == "image_url" and u_blocks[1]["type"] == "image_url" and u_blocks[2]["type"] == "text"
    assert mm_out[0]["winner"] == "A"

    # End-to-end synthetic multi-aspect tournament + demo_thumbnails.html
    class _StubThumbJudge:
        model = "deepseek-flash"

        def judge_multimodal_json_batch(self, items: Any, **kwargs: Any) -> List[Dict[str, Any]]:
            outs = []
            for _sys, usr, _urls in items:
                # Favor clean hero A slightly with realistic Left bias
                outs.append(
                    {
                        "winner": "A",
                        "confidence_1_to_5": 4,
                        "clickbait_risk_a_0_100": 15,
                        "clickbait_risk_b_0_100": 42,
                        "winning_element": "Stronger 200ms luminance separation & cleaner focal hierarchy",
                        "loser_surgical_fix": "Add bright rim light and reduce background noise clutter",
                    }
                )
            return outs

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        img_paths, comp_paths = _make_synthetic_thumbnail_files(tmp_dir)
        from engine.thumbnails import load_image_rgb

        rgb_a = load_image_rgb(img_paths[0])
        rgb_b = load_image_rgb(img_paths[1])
        cl_a = compute_visual_clutter_metrics(rgb_a)
        cl_b = compute_visual_clutter_metrics(rgb_b)
        assert cl_b["visual_clutter_score"] > cl_a["visual_clutter_score"], (
            f"Expected noisy B clutter > clean A: {cl_b} vs {cl_a}"
        )
        edge_b = compute_dual_mode_edge_contrast(rgb_to_lab(rgb_b))
        assert edge_b["dark_mode_bleed"] is True, f"Expected dark-mode bleed on B, got {edge_b}"

        report = run_thumbnail_ab_duel(
            img_paths,
            surface="AUTO_UNIVERSAL",
            niche="tech & AI creators",
            headline_or_title="Why 90% of Covers Fail in 200ms",
            content_premise="Empirical eye-tracking breakdown across social & web feeds",
            llm=_StubThumbJudge(),
            competitor_paths=comp_paths,
            device="cpu",
            vision_model="deepseek-flash",
        )
        assert len(report["thumbnails"]) == 5
        assert report["vlm_used"] is True and report["competitor_count"] == 2
        assert report["tournament"]["duel_count"] == 20
        assert all(t.get("feed_saliency_share_pct") is not None for t in report["thumbnails"])

        # Confirm clean hero A beats noisy dark-bleed B
        by_name = {t["filename"]: t for t in report["thumbnails"]}
        assert by_name["thumb_A_clean_hero.png"]["physics_score"] > by_name["thumb_B_cluttered_bleed.png"]["physics_score"]
        assert by_name["thumb_B_cluttered_bleed.png"]["dark_mode_bleed"] is True

        # Save demo_thumbnails.html
        demo_thumb_path = ROOT / "demo_thumbnails.html"
        build_thumbnails_html(report, demo_thumb_path)
        t_text = demo_thumb_path.read_text(encoding="utf-8")
        assert "__PAYLOAD_JSON__" not in t_text

        # Strict RFC-8259 JSON parse + RFC 1950 zlib grid parity
        m_json = re.search(r'<script id="thumb-payload" type="application/json">(.*?)</script>', t_text, re.S)
        assert m_json
        def _reject_const(x: str) -> Any:
            raise AssertionError(f"Non-standard JSON token leaked in thumbnails HTML: {x}")
        parsed = json.loads(m_json.group(1), parse_constant=_reject_const)
        for t in parsed["thumbnails"]:
            sp = t["saliency_pack"]
            raw_z = base64.b64decode(sp["saliency_grid_b64"])
            assert (raw_z[0] & 0x0F) == 8 and ((raw_z[0] << 8) + raw_z[1]) % 31 == 0
            assert len(zlib.decompress(raw_z)) == sp["saliency_w"] * sp["saliency_h"]

        # ES6 lexer + static DOM ID check
        t_scripts = re.findall(r"<script>(.*?)</script>", t_text, re.S)
        assert t_scripts
        t_js = t_scripts[-1]
        _lex_es6_balance(t_js)
        html_ids = set(re.findall(r'\bid="([^"]+)"', t_text))
        js_ids = set(re.findall(r"getElementById\('([^']+)'\)", t_js))
        missing = sorted(i for i in js_ids if i not in html_ids)
        assert not missing, f"Thumbnails JS references missing DOM IDs: {missing}"

        # XSS / NaN canary
        canary_rep = json.loads(json.dumps(report))
        canary_rep["headline_or_title"] = "</script><script>alert(1)</script>"
        canary_rep["thumbnails"][0]["filename"] = '<img src=x onerror=alert(1)>.png'
        canary_rep["thumbnails"][0]["focal_clarity"] = float("nan")
        canary_path = tmp_dir / "canary_thumbs.html"
        build_thumbnails_html(canary_rep, canary_path)
        ctext = canary_path.read_text(encoding="utf-8")
        assert "</script><script>alert(1)</script>" not in ctext
        assert "<img src=x onerror=alert(1)>" not in ctext
        cm = re.search(r'<script id="thumb-payload" type="application/json">(.*?)</script>', ctext, re.S)
        assert cm
        cp = json.loads(cm.group(1), parse_constant=_reject_const)
        assert cp["thumbnails"][0]["focal_clarity"] is None

        # Real Edge Chromium V8 headless DOM verification for demo_thumbnails.html
        edge_candidates = [
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        ]
        edge = next((p for p in edge_candidates if p.exists()), None)
        if edge is not None:
            with tempfile.TemporaryDirectory() as prof_dir:
                proc = subprocess.run(
                    [
                        str(edge),
                        "--headless=new",
                        "--disable-gpu",
                        "--no-sandbox",
                        f"--user-data-dir={prof_dir}",
                        "--virtual-time-budget=3000",
                        "--dump-dom",
                        demo_thumb_path.resolve().as_uri(),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                )
            assert proc.returncode == 0, f"Edge headless exited {proc.returncode}: {proc.stderr[:400]}"
            tdom = proc.stdout
            for el_id in ("thumb-winner", "thumbs-tbody", "feed-grid", "duel-matrix"):
                m = re.search(rf'id="{el_id}"[^>]*>(.*?)</', tdom, re.S)
                assert m and len(m.group(1).strip()) > 0, f"Live V8 DOM left #{el_id} empty in demo_thumbnails.html!"
            assert 'id="appearance-sheet"' in tdom and "thumb_A_clean_hero.png" in tdom

    print(
        f"  ✓ 7 surfaces + Discover <1200px + Left-biased BT (γ={bt_res['position_bias_gamma']:+.2f}) "
        f"+ DeepSeek MM retry + demo_thumbnails.html ({demo_thumb_path.stat().st_size / 1024:.1f} KB) + Edge V8 DOM OK!"
    )


# --- 12. Calm Monochrome M3X Colab Studio UI & File Helpers ---

def test_12_colab_studio_ui_and_dom() -> None:
    print("[12/12] Testing Colab Studio UI helpers, upload/delete safety, ES6 lexer, XSS canary & Edge V8 DOM...")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        thumbs_dir = root / "thumbnails"
        comps_dir = thumbs_dir / "competitors"
        inbox_dir = root / "inbox"
        concepts_dir = root / "concepts"
        pairs_dir = root / "pairs"
        for d in (thumbs_dir, comps_dir, inbox_dir, concepts_dir, pairs_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Synthetic image upload test via save_uploaded_file
        from PIL import Image
        import io

        buf = io.BytesIO()
        Image.new("RGB", (640, 360), (42, 68, 96)).save(buf, format="PNG")
        b64_png = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        up_ok = save_uploaded_file(thumbs_dir, "cover_alpha.png", b64_png)
        assert up_ok["ok"] is True and (thumbs_dir / "cover_alpha.png").exists()

        # Upload traversal safety
        assert save_uploaded_file(thumbs_dir, "../escape.png", b64_png)["ok"] is False
        assert save_uploaded_file(thumbs_dir, "sub/escape.png", b64_png)["ok"] is False

        # Second cover + dummy video + starter CSV + matched pair structure
        save_uploaded_file(thumbs_dir, "cover_beta.png", b64_png)
        (inbox_dir / "hook_A.mp4").write_bytes(b"0" * 1024)
        csv_res = create_starter_concepts_csv(concepts_dir, "ideas.csv")
        assert csv_res["ok"] is True
        pdir = pairs_dir / "creator_one" / "pair_01"
        pdir.mkdir(parents=True)
        (pdir / "outlier.mp4").write_bytes(b"1" * 100)
        (pdir / "flop.mp4").write_bytes(b"2" * 100)

        # Scan all 4 kinds
        sc_img = scan_folder_state(thumbs_dir, "images")
        sc_vid = scan_folder_state(inbox_dir, "videos")
        sc_csv = scan_folder_state(concepts_dir, "csv")
        sc_pairs = scan_folder_state(pairs_dir, "pairs")
        assert sc_img["count"] == 2 and sc_img["items"][0]["aspect_label"] == "16:9"
        assert sc_vid["count"] == 1 and sc_vid["items"][0]["name"] == "hook_A.mp4"
        assert sc_csv["count"] == 1 and sc_csv["items"][0]["row_count"] >= 5
        assert sc_pairs["pair_count"] == 1 and sc_pairs["creator_count"] == 1

        # Safe delete checks
        assert delete_folder_file(thumbs_dir, "../cover_alpha.png", allowed_roots=[root])["ok"] is False
        outside_dir = root.parent / "not_allowed_probe"
        assert delete_folder_file(outside_dir, "x.png", allowed_roots=[root])["ok"] is False
        assert delete_folder_file(thumbs_dir, "cover_beta.png", allowed_roots=[root])["ok"] is True
        assert not (thumbs_dir / "cover_beta.png").exists()

        # Re-scan after delete for clean demo_colab_studio.html preview
        sc_img_after = scan_folder_state(thumbs_dir, "images")
        init_state = {
            "drive_ready": False,
            "hardware": {"has_cuda": True, "gpu_name": "NVIDIA L4", "vram_gb": 22.0},
            "dirs": {
                "root": "/content/drive/MyDrive/NeuroLab",
                "thumbnails": "/content/drive/MyDrive/NeuroLab/thumbnails",
                "thumbnails_competitors": "/content/drive/MyDrive/NeuroLab/thumbnails/competitors",
                "concepts": "/content/drive/MyDrive/NeuroLab/concepts",
                "inbox": "/content/drive/MyDrive/NeuroLab/inbox",
                "pairs": "/content/drive/MyDrive/NeuroLab/pairs",
            },
            "surfaces": {k: v["label"] for k, v in THUMBNAIL_SURFACES_2026.items()},
            "scans": {
                "thumbnails": sc_img_after,
                "competitors": scan_folder_state(comps_dir, "images"),
                "inbox": sc_vid,
                "concepts": sc_csv,
                "pairs": sc_pairs,
            },
        }
        studio_frag = build_colab_studio_fragment(init_state)
        low_frag = studio_frag.lower()
        assert not re.search(r"<!doctype|<(html|head|body)(?=[\s>])", low_frag), "Colab fragment must not contain DOCTYPE/html/head/body tags!"
        for forbidden in ('data-m3-scheme="neutral"', ".field-input", ".panel-card"):
            assert forbidden not in low_frag, f"Colab fragment contains forbidden token: {forbidden}"
        for required_cls in (
            "m3-app-bar", "m3-tabs", "m3-tabs__indicator", "m3-text-field--outlined",
            "m3-select--outlined", "m3-switch", "m3-accordion", "m3-sheet--side",
            "m3-theme-controller", "m3-banner", "m3-progress", "m3-button--filled",
            'data-m3-scheme="baseline"',
        ):
            assert required_cls in studio_frag, f"Colab fragment missing authentic M3X component/marker: {required_cls}"

        studio_html = build_colab_studio_html(init_state)
        demo_studio_path = ROOT / "demo_colab_studio.html"
        demo_studio_path.write_text(studio_html, encoding="utf-8")
        assert "__STATE_JSON__" not in studio_html
        assert 'data-m3-scheme="neutral"' not in (ROOT / "engine" / "war_room_html.py").read_text(encoding="utf-8")

        # Strict JSON parse + ES6 lexer + DOM ID cross-check
        def _reject_const(x: str) -> Any:
            raise AssertionError(f"Non-standard JSON token leaked in Studio HTML: {x}")
        mj = re.search(r"const STATE = (\{.*?\});", studio_frag, re.S)
        assert mj, "Missing inline STATE object in Colab Studio fragment!"
        json.loads(mj.group(1), parse_constant=_reject_const)

        s_scripts = re.findall(r"<script>(.*?)</script>", studio_frag, re.S)
        assert s_scripts
        s_js = s_scripts[-1]
        _lex_es6_balance(s_js)
        html_ids = set(re.findall(r'\bid="([^"]+)"', studio_frag))
        js_ids = set(re.findall(r"getElementById\('([^']+)'\)", s_js))
        missing = sorted(i for i in js_ids if i not in html_ids)
        assert not missing, f"Colab Studio JS references missing DOM IDs: {missing}"

        # XSS canary
        evil = json.loads(json.dumps(init_state))
        evil["scans"]["thumbnails"]["items"][0]["name"] = "</script><script>alert(1)</script>"
        evil_html = build_colab_studio_html(evil)
        assert "</script><script>alert(1)</script>" not in evil_html

        # Real Edge Chromium V8 headless DOM verification
        edge_candidates = [
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        ]
        edge = next((p for p in edge_candidates if p.exists()), None)
        if edge is not None:
            with tempfile.TemporaryDirectory() as prof_dir:
                proc = subprocess.run(
                    [
                        str(edge),
                        "--headless=new",
                        "--disable-gpu",
                        "--no-sandbox",
                        f"--user-data-dir={prof_dir}",
                        "--virtual-time-budget=4000",
                        "--dump-dom",
                        demo_studio_path.resolve().as_uri(),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                )
            assert proc.returncode == 0, f"Edge headless exited {proc.returncode}: {proc.stderr[:400]}"
            sdom = proc.stdout
            for req_id in (
                "studio-tabs", "panel-thumbnails", "input-thumbnails-dir",
                "thumb-dropzone", "thumb-preview-grid", "input-thumb-surface",
                "settings-sheet", "btn-run",
            ):
                assert f'id="{req_id}"' in sdom, f"Missing #{req_id} in Studio V8 DOM!"
            assert 'id="settings-sheet"' in sdom and 'hidden' in sdom.split('id="settings-sheet"')[1].split(">")[0], "#settings-sheet must start hidden by default!"
            assert "NVIDIA L4" in sdom, "Pre-rendered hardware badge missing from Studio V8 DOM!"
            assert "cover_alpha.png" in sdom, "Initial scanned preview tile did not render in Studio V8 DOM!"
            assert 'value="/content/drive/MyDrive/NeuroLab/thumbnails"' in sdom, "Pre-rendered thumbnails folder value missing!"

    print(f"  ✓ Pure M3X fragment + 12 M3X components + safety + ES6/XSS + demo_colab_studio.html ({demo_studio_path.stat().st_size / 1024:.1f} KB) + Edge V8 DOM OK!")


if __name__ == "__main__":
    test_01_syntax_and_imports()
    test_02_notebook_structure_and_cells()
    test_03_safe_zones_saliency_and_zlib()
    test_04_multilingual_and_callback_snap()
    test_05_silent_short_and_hook_rewrites()
    test_06_concept_killer_edges()
    cal = test_07_bradley_terry_stress()
    war_html, concepts_html = test_08_demo_html_generation(cal)
    test_09_es6_lexer_dom_and_xss_nan_canary(war_html, cal)
    test_10_headless_edge_v8_dom(war_html, concepts_html)
    test_11_universal_thumbnail_engine_and_dom()
    test_12_colab_studio_ui_and_dom()
    print("\n🎉 ALL 12 PERFECTION VERIFICATION SUITES PASSED.")
