"""Cognitive intelligence layer — Apache-2.0 open weights, zero gated tokens.

Includes:
  1. Auto-hardware Qwen3 / Qwen3-VL loaders (4-bit NF4 FP16 on T4; BF16 on L4/A100).
  2. Unicode-safe exact Shannon word surprisal with Oh & Schuler (EMNLP 2024) BOW correction.
  3. Staggered Open-Loop Curiosity Debt + Zero-Exit-Ramp + Tri-Signal Loop Engine.
  4. Anti-sycophancy 12-Persona Tail-Variance Council + Loop 1 Pre-Shoot Concept Killer.
  5. Surgical 0-3s Hook Rewriter verified by Goldilocks Shannon surprisal.
"""

from __future__ import annotations

import base64
import json
import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .colab_runtime import get_dtype_kwargs, unload_gpu_model

# CPU-only cache keyed by (name_or_path, class_name, vocab_size) -> zero VRAM leak across unloads.
_BOW_MASK_CPU_CACHE: Dict[Tuple[str, str, int], Any] = {}


def clear_cognitive_caches() -> None:
    """Clears cached tokenizer masks when switching models."""
    _BOW_MASK_CPU_CACHE.clear()


# --- Pure-stdlib Unicode Tokenization & Multilingual Helpers (zero extra deps) ---

_APOSTROPHE_GLUE_RE = re.compile(r"['’`ʼ]")


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF      # CJK Unified
        or 0x3400 <= cp <= 0x4DBF   # CJK Ext A
        or 0x3040 <= cp <= 0x30FF   # Hiragana / Katakana
        or 0xF900 <= cp <= 0xFAFF   # CJK Compatibility
    )


def _unicode_tokenize(text: str) -> List[str]:
    """Script-agnostic tokenizer preserving Indic/Arabic combining marks (Mn/Mc/Me),
    joining internal apostrophes (don't -> dont), and segmenting unspaced CJK into bigrams."""
    norm = unicodedata.normalize("NFKC", str(text or "")).casefold()
    tokens: List[str] = []
    buf: List[str] = []

    def _flush_buf() -> None:
        if not buf:
            return
        tok = _APOSTROPHE_GLUE_RE.sub("", "".join(buf))
        buf.clear()
        if not tok:
            return
        if any(_is_cjk_char(c) for c in tok):
            cjk_seq = [c for c in tok if _is_cjk_char(c) or unicodedata.category(c)[0] in ("L", "N")]
            if len(cjk_seq) == 1:
                tokens.append(cjk_seq[0])
            else:
                tokens.extend(cjk_seq[i] + cjk_seq[i + 1] for i in range(len(cjk_seq) - 1))
        else:
            tokens.append(tok)

    for ch in norm:
        cat0 = unicodedata.category(ch)[0]
        if cat0 in ("L", "N", "M"):
            buf.append(ch)
        elif ch in ("'", "’", "ʼ") and buf:
            buf.append(ch)
        else:
            _flush_buf()
    _flush_buf()
    return tokens


def _count_dm_units(text: str) -> Tuple[int, bool]:
    """Returns (unit_count, is_cjk_dominant). CJK uses char count (~2 chars ≈ 1 word)."""
    norm = unicodedata.normalize("NFKC", str(text or "")).strip()
    cjk_chars = [c for c in norm if _is_cjk_char(c)]
    non_space = [c for c in norm if not c.isspace()]
    if non_space and (len(cjk_chars) / len(non_space)) >= 0.5:
        return len(cjk_chars), True
    return len(_unicode_tokenize(norm)), False


def _compile_unicode_phrase_re(phrases: Sequence[str], anchor_start: bool = False) -> re.Pattern[str]:
    """Unicode-boundary phrase regex immune to Python re \\b failure on Indic Mn/Mc marks."""
    body = "|".join(phrases)
    delim = r"[\s,.;:!?।॥\-–—\"'()\[\]]"
    if anchor_start:
        return re.compile(rf"^\s*(?:{body})(?=$|{delim})", re.I | re.U)
    return re.compile(rf"(?:^|(?<={delim}))(?:{body})(?=$|{delim})", re.I | re.U)


def _parse_binary_flag(val: Any) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return 1 if math.isfinite(val) and val >= 0.5 else 0
    s = str(val or "").strip().lower()
    return 1 if s in ("1", "true", "yes", "y") else 0


def _parse_float_ts(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(val) else None
    m = re.search(r"-?\d+(?:\.\d+)?", str(val))
    return float(m.group(0)) if m else None


def _parse_stakes(val: Any, default: int = 2) -> int:
    f = _parse_float_ts(val)
    return int(np.clip(int(round(f)) if f is not None else default, 1, 5))


def _resolve_bos_id(tokenizer: Any) -> int:
    unk_id = getattr(tokenizer, "unk_token_id", -1)
    cands: List[Any] = [getattr(tokenizer, "bos_token_id", None)]
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        cands.append(tokenizer.convert_tokens_to_ids("<|endoftext|>"))
    cands.append(getattr(tokenizer, "eos_token_id", None))
    for cand in cands:
        if isinstance(cand, int) and cand >= 0 and cand != unk_id:
            return cand
    return 0


def _detect_gpu_info() -> Dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"name": "CPU", "vram_gb": 0.0, "bf16_native": False, "compute_dtype": torch.float32}
    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    vram_gb = props.total_memory / (1024 ** 3)
    bf16_native = major >= 8
    return {
        "name": props.name,
        "vram_gb": round(vram_gb, 2),
        "sm": f"{major}.{minor}",
        "bf16_native": bf16_native,
        "compute_dtype": torch.bfloat16 if bf16_native else torch.float16,
    }


def load_surprisal_base_model(model_id: str = "Qwen/Qwen3-1.7B-Base"):
    """Loads unquantized Base LM (~3.5 GB) in native FP16 (T4) or BF16 (L4/A100)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpu = _detect_gpu_info()
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        attn_implementation="sdpa",
        **get_dtype_kwargs(gpu["compute_dtype"]),
    )
    model.eval()
    return model, tokenizer, gpu


def load_qwen_text_model(model_id: str = "Qwen/Qwen3-8B", force_4bit: bool = False):
    """Auto-selects 4-bit NF4 + FP16 compute on T4 (16 GB) and BF16 on L4/A100."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    gpu = _detect_gpu_info()
    use_4bit = force_4bit or (gpu["vram_gb"] < 21.5) or (not gpu["bf16_native"])
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        eot = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        tokenizer.pad_token_id = eot if (isinstance(eot, int) and eot >= 0) else tokenizer.eos_token_id

    load_kwargs: Dict[str, Any] = {
        "device_map": "auto",
        "attn_implementation": "sdpa",
    }
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=gpu["compute_dtype"],
        )
        load_kwargs.update(get_dtype_kwargs(gpu["compute_dtype"]))
    else:
        load_kwargs.update(get_dtype_kwargs(torch.bfloat16))

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    return model, tokenizer, {**gpu, "quantized_4bit": use_4bit}


def load_qwen_vlm(model_id: str = "Qwen/Qwen3-VL-8B-Instruct"):
    """Loads Qwen3-VL via AutoModelForImageTextToText (4-bit NF4 on <34 GB VRAM, BF16 on A100+)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    gpu = _detect_gpu_info()
    use_4bit = gpu["vram_gb"] < 34.0
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=256 * 28 * 28,
        max_pixels=(512 if gpu["vram_gb"] < 20 else 768) * 28 * 28,
    )
    load_kwargs: Dict[str, Any] = {
        "device_map": "auto",
        "attn_implementation": "sdpa",
    }
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=gpu["compute_dtype"],
        )
        load_kwargs.update(get_dtype_kwargs(gpu["compute_dtype"]))
    else:
        load_kwargs.update(get_dtype_kwargs(torch.bfloat16))

    model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
    model.eval()
    return model, processor, {**gpu, "quantized_4bit": use_4bit}


def caption_boundary_image_pairs(
    image_pairs: Sequence[Tuple[str, str]],
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
) -> List[Tuple[str, str]]:
    """Batch-captions (frame0_path, frame_end_path) JPEGs loading Qwen3-VL ONLY ONCE."""
    if not image_pairs:
        return []
    import torch
    from PIL import Image

    prompts = [
        "Describe this opening frame (Frame 0) of a short-form video in <=18 concrete words: subject, emotion, text overlay, visual contrast.",
        "Describe this final frame of a short-form video in <=18 concrete words: subject, visual state, payoff/reveal object, text overlay.",
    ]
    model, processor, _ = load_qwen_vlm(model_id)
    results: List[Tuple[str, str]] = []
    try:
        with torch.inference_mode():
            for p0, p1 in image_pairs:
                caps: List[str] = []
                for img_path, p_txt in ((p0, prompts[0]), (p1, prompts[1])):
                    try:
                        img = Image.open(img_path).convert("RGB")
                        messages = [
                            {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": p_txt}]}
                        ]
                        inputs = processor.apply_chat_template(
                            messages,
                            tokenize=True,
                            add_generation_prompt=True,
                            return_dict=True,
                            return_tensors="pt",
                        )
                        inputs = {k: v.to(model.device) for k, v in inputs.items()}
                        inputs.pop("token_type_ids", None)
                        gen = model.generate(
                            **inputs,
                            max_new_tokens=60,
                            do_sample=True,
                            temperature=0.4,
                            top_p=0.8,
                            top_k=20,
                            repetition_penalty=1.05,
                        )
                        trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], gen)]
                        txt = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL)
                        txt = re.sub(r"<think>.*$", "", txt, flags=re.DOTALL).strip()
                        caps.append(txt)
                    except Exception:
                        caps.append("")
                results.append((caps[0], caps[1]))
    finally:
        del model, processor
        unload_gpu_model()
    return results


def caption_boundary_keyframes(
    video_path: str,
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
) -> Tuple[str, str]:
    """VFR-safe single-video Frame 0 + Final Frame caption helper (uses POS_MSEC + sequential fallback)."""
    import cv2
    import tempfile
    from pathlib import Path
    from .colab_runtime import probe_media

    info = probe_media(video_path)
    dur_s = float(info.get("duration_sec") or 0.0)
    cap = cv2.VideoCapture(video_path)
    ok0, f0 = cap.read()
    f1 = None
    if ok0:
        if dur_s > 0.3:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, (dur_s - 0.15) * 1000.0))
            ok1, cand = cap.read()
            if ok1 and cand is not None:
                f1 = cand
        if f1 is None:
            # Sequential fallback to last decodable frame
            last = f0
            while True:
                ok_n, nxt = cap.read()
                if not ok_n or nxt is None:
                    break
                last = nxt
            f1 = last
    cap.release()
    if not ok0 or f0 is None or f1 is None:
        return "", ""

    with tempfile.TemporaryDirectory() as td:
        p0, p1 = str(Path(td) / "f0.jpg"), str(Path(td) / "f1.jpg")
        cv2.imwrite(p0, f0)
        cv2.imwrite(p1, f1)
        return caption_boundary_image_pairs([(p0, p1)], model_id=model_id)[0]


def safe_parse_json(raw_text: str) -> Dict[str, Any]:
    """Strips closed/unclosed <think> tags and markdown code fences, then repairs JSON safely."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(raw_text or ""), flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    if not cleaned:
        return {}
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {"_value": parsed}
    except json.JSONDecodeError:
        try:
            from json_repair import repair_json

            repaired = json.loads(repair_json(cleaned))
            return repaired if isinstance(repaired, dict) else {"_value": repaired}
        except Exception:
            return {"_parse_error": True, "_raw": cleaned[:500]}


class LLMBackend(Protocol):
    def generate_json_batch(
        self,
        prompts: List[Tuple[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ) -> List[Dict[str, Any]]: ...


class LocalQwenBackend:
    """Zero-API-cost Colab GPU backend using Qwen3-8B with enable_thinking=False & OOM backoff."""

    def __init__(self, model: Any, tokenizer: Any, batch_size: Optional[int] = None):
        self.model = model
        self.tokenizer = tokenizer
        vram = _detect_gpu_info()["vram_gb"]
        self.batch_size = batch_size or (12 if vram >= 35 else (4 if vram >= 20 else 3))

    def _run_chunk(self, chunk: List[Tuple[str, str]], max_new_tokens: int, temperature: float) -> List[Dict[str, Any]]:
        import torch

        rendered = [
            self.tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for sys_p, usr_p in chunk
        ]
        max_len = min(int(getattr(self.tokenizer, "model_max_length", 4096) or 4096), 4096)
        enc = self.tokenizer(
            rendered,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        ).to(self.model.device)
        in_len = enc["input_ids"].shape[1]
        # Never use greedy temp=0 or presence_penalty in native HF generate() with Qwen3.
        out_ids = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=max(0.15, temperature),
            top_p=0.8,
            top_k=20,
            repetition_penalty=1.05,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        decoded = self.tokenizer.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
        out: List[Dict[str, Any]] = []
        for txt in decoded:
            try:
                out.append(safe_parse_json(txt))
            except Exception:
                out.append({"_parse_error": True, "_raw": txt[:400]})
        return out

    def generate_json_batch(
        self,
        prompts: List[Tuple[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ) -> List[Dict[str, Any]]:
        import torch

        if not prompts:
            return []
        results: List[Dict[str, Any]] = []
        cur_bs = max(1, self.batch_size)
        pos = 0
        with torch.inference_mode():
            while pos < len(prompts):
                chunk = prompts[pos : pos + cur_bs]
                try:
                    results.extend(self._run_chunk(chunk, max_new_tokens, temperature))
                    pos += len(chunk)
                except Exception as exc:
                    if "OutOfMemoryError" in type(exc).__name__ and len(chunk) > 1:
                        cur_bs = max(1, len(chunk) // 2)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    results.extend({"_parse_error": True, "_error": str(exc)[:200]} for _ in chunk)
                    pos += len(chunk)
        return results


class OpenAICompatibleBackend:
    """Official DeepSeek V4.1 API & OpenAI-compatible gateway backend (text + native multimodal)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "deepseek-flash",
        max_workers: int = 8,
        client: Any = None,
    ):
        self.base_url = str(base_url)
        self.model = model
        self.max_workers = max_workers
        self.is_deepseek = (
            ("api.deepseek.com" in self.base_url.lower())
            or str(model).lower().startswith("deepseek-")
        )
        if client is not None:
            self.client = client
        else:
            from openai import OpenAI

            self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=60.0, max_retries=3)

    def _thinking_extra(self) -> Dict[str, Any]:
        return {"thinking": {"type": "disabled"}} if self.is_deepseek else {"enable_thinking": False}

    def _call_one(self, sys_p: str, usr_p: str, max_new_tokens: int, temperature: float) -> Dict[str, Any]:
        # DeepSeek requires the literal word "json" in prompt when response_format=json_object.
        if "json" not in (sys_p + " " + usr_p).lower():
            usr_p = f"{usr_p}\nOutput strict JSON."
        thinking_extra = self._thinking_extra()
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": 0.8,
            "response_format": {"type": "json_object"},
        }
        try:
            try:
                resp = self.client.chat.completions.create(**kwargs, extra_body=thinking_extra)
            except Exception:
                resp = self.client.chat.completions.create(**kwargs)
            raw_content = (resp.choices[0].message.content or "").strip()
            if not raw_content:
                # DeepSeek JSON-mode may replace non-JSON output with spaces -> retry once without response_format.
                retry_kwargs = {k: v for k, v in kwargs.items() if k != "response_format"}
                if self.is_deepseek:
                    resp = self.client.chat.completions.create(**retry_kwargs, extra_body=thinking_extra)
                else:
                    resp = self.client.chat.completions.create(**retry_kwargs)
                raw_content = (resp.choices[0].message.content or "").strip()
            return safe_parse_json(raw_content or "{}")
        except Exception as exc:
            return {"_parse_error": True, "_error": str(exc)[:250]}

    def _caption_one_pair(self, pair: Tuple[str, str], v_model: str) -> Tuple[str, str]:
        prompts = (
            "Describe this opening frame (Frame 0) of a short-form video in <=18 concrete words: subject, emotion, text overlay, visual contrast.",
            "Describe this final frame of a short-form video in <=18 concrete words: subject, visual state, payoff/reveal object, text overlay.",
        )
        thinking_extra = self._thinking_extra()
        caps: List[str] = []
        for img_path, p_txt in zip(pair, prompts):
            try:
                with open(img_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("ascii")
                data_url = f"data:image/jpeg;base64,{b64}"
                kwargs: Dict[str, Any] = {
                    "model": v_model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": p_txt},
                                {"type": "image_url", "image_url": {"url": data_url, "detail": "low"}},
                            ],
                        }
                    ],
                    "max_tokens": 80,
                    "temperature": 0.3,
                }
                try:
                    resp = self.client.chat.completions.create(**kwargs, extra_body=thinking_extra)
                except Exception:
                    resp = self.client.chat.completions.create(**kwargs)
                txt = resp.choices[0].message.content or ""
                txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL)
                txt = re.sub(r"<think>.*$", "", txt, flags=re.DOTALL).strip()
                caps.append(txt)
            except Exception:
                caps.append("")
        return (caps[0], caps[1])

    def caption_image_pairs(
        self,
        image_pairs: Sequence[Tuple[str, str]],
        vision_model: Optional[str] = None,
    ) -> List[Tuple[str, str]]:
        """Batch-captions (frame0_jpeg, frame_end_jpeg) pairs via native multimodal API (zero local VLM VRAM)."""
        from concurrent.futures import ThreadPoolExecutor

        if not image_pairs:
            return []
        v_model = vision_model or ("deepseek-flash" if self.is_deepseek else self.model)
        with ThreadPoolExecutor(max_workers=min(4, max(1, self.max_workers))) as pool:
            return list(pool.map(lambda pair: self._caption_one_pair(pair, v_model), image_pairs))

    def _call_multimodal_one(
        self,
        sys_p: str,
        usr_p: str,
        image_data_urls: Sequence[str],
        v_model: str,
        max_new_tokens: int,
        temperature: float,
    ) -> Dict[str, Any]:
        """Single multi-image chat completion returning strict parsed JSON (DeepSeek V4.1 / OpenAI-compat)."""
        if "json" not in (sys_p + " " + usr_p).lower():
            usr_p = f"{usr_p}\nOutput strict JSON."
        content_blocks: List[Dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": str(url)}}
            for url in image_data_urls
            if url
        ]
        content_blocks.append({"type": "text", "text": usr_p})
        thinking_extra = self._thinking_extra()
        kwargs: Dict[str, Any] = {
            "model": v_model,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": content_blocks},
            ],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": 0.8,
            "response_format": {"type": "json_object"},
        }
        try:
            try:
                resp = self.client.chat.completions.create(**kwargs, extra_body=thinking_extra)
            except Exception:
                resp = self.client.chat.completions.create(**kwargs)
            raw_content = (resp.choices[0].message.content or "").strip()
            if not raw_content:
                retry_kwargs = {k: v for k, v in kwargs.items() if k != "response_format"}
                if self.is_deepseek:
                    resp = self.client.chat.completions.create(**retry_kwargs, extra_body=thinking_extra)
                else:
                    resp = self.client.chat.completions.create(**retry_kwargs)
                raw_content = (resp.choices[0].message.content or "").strip()
            return safe_parse_json(raw_content or "{}")
        except Exception as exc:
            return {"_parse_error": True, "_error": str(exc)[:250]}

    def judge_multimodal_json_batch(
        self,
        items: Sequence[Tuple[str, str, Sequence[str]]],
        vision_model: Optional[str] = None,
        max_new_tokens: int = 384,
        temperature: float = 0.25,
    ) -> List[Dict[str, Any]]:
        """Batch-executes multi-image visual judging prompts (Image A -> Image B -> text prompt)."""
        from concurrent.futures import ThreadPoolExecutor

        if not items:
            return []
        v_model = vision_model or ("deepseek-flash" if self.is_deepseek else self.model)
        with ThreadPoolExecutor(max_workers=min(4, max(1, self.max_workers))) as pool:
            return list(
                pool.map(
                    lambda it: self._call_multimodal_one(
                        it[0], it[1], it[2], v_model, max_new_tokens, temperature
                    ),
                    items,
                )
            )

    def generate_json_batch(
        self,
        prompts: List[Tuple[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ) -> List[Dict[str, Any]]:
        from concurrent.futures import ThreadPoolExecutor

        if not prompts:
            return []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(lambda p: self._call_one(p[0], p[1], max_new_tokens, temperature), prompts))


def caption_boundary_image_pairs_api(
    image_pairs: Sequence[Tuple[str, str]],
    base_url: str,
    api_key: str,
    model: str = "deepseek-flash",
    client: Any = None,
) -> List[Tuple[str, str]]:
    """Convenience helper routing boundary keyframe captioning through DeepSeek V4.1 / OpenAI-compat vision API."""
    backend = OpenAICompatibleBackend(base_url, api_key, model=model, client=client)
    return backend.caption_image_pairs(image_pairs, vision_model=model)


# --- Puzzle 1: Strided Single-Pass Shannon Surprisal + Oh & Schuler (EMNLP 2024) BOW Correction ---

def _get_bow_mask(tokenizer: Any, vocab_size: int, device: Any):
    import torch

    key = (str(getattr(tokenizer, "name_or_path", "")), type(tokenizer).__name__, int(vocab_size))
    mask_cpu = _BOW_MASK_CPU_CACHE.get(key)
    if mask_cpu is None:
        mask_cpu = torch.zeros(vocab_size, dtype=torch.bool)
        vocab = tokenizer.get_vocab()
        unk_id = getattr(tokenizer, "unk_token_id", -1)
        special_eow = set()
        for tok_name in ("<|endoftext|>", "<|im_end|>", "<|eot_id|>", "<end_of_turn>"):
            tid = tokenizer.convert_tokens_to_ids(tok_name)
            if isinstance(tid, int) and 0 <= tid < vocab_size and tid != unk_id:
                special_eow.add(tid)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos_id, int) and 0 <= eos_id < vocab_size:
            special_eow.add(eos_id)

        bow_prefixes = ("\u0120", "\u010a", "\u0109", "\u010d", "\u2581")  # GPT-2/Qwen + SentencePiece
        for tok_str, tid in vocab.items():
            if not (0 <= tid < vocab_size) or not tok_str:
                continue
            if tid in special_eow or tok_str.startswith(bow_prefixes) or tok_str[0].isspace():
                mask_cpu[tid] = True
        _BOW_MASK_CPU_CACHE[key] = mask_cpu
    return mask_cpu.to(device)


def compute_word_surprisal(
    whisper_words: List[Dict[str, Any]],
    duration_s: float,
    model: Any,
    tokenizer: Any,
    apply_bow_correction: bool = True,
) -> Dict[str, Any]:
    """Exact Shannon surprisal (-log2 P(w_t | w_<t)) aligned to Whisper word timestamps.

    Uses strided single-pass log_softmax (prevents OOM on long clips and halves FP32 VRAM),
    CPU-cached BOW masks (supports Qwen/GPT-2 BPE & SentencePiece ▁), and exact
    partition-preserving token-to-word assignment so standalone 'Ġ' tokens are never dropped.
    """
    import torch
    import torch.nn.functional as F

    clean_words: List[Dict[str, Any]] = []
    char_spans: List[Tuple[int, int]] = []
    pieces: List[str] = []
    cursor = 0
    for w in whisper_words:
        txt = re.sub(r"\s+", " ", str(w.get("word", "")).strip())
        if not txt:
            continue
        if pieces:
            pieces.append(" ")
            cursor += 1
        c_start = cursor
        pieces.append(txt)
        cursor += len(txt)
        char_spans.append((c_start, cursor))
        clean_words.append({"word": txt, "start": float(w["start"]), "end": float(w["end"])})

    t_sec = max(1, int(math.ceil(max(0.0, duration_s))))
    empty_res = {
        "words": [],
        "surprisal_per_sec": [0.0] * t_sec,
        "has_speech": False,
        "features": {
            "hook_surprisal_mean_0_3s": 0.0,
            "hook_surprisal_peak_0_3s": 0.0,
            "surprisal_entropy_rate_bps": 0.0,
            "surprisal_burstiness_cv": 0.0,
            "payoff_surprisal_spike_last15": 1.0,
        },
    }
    if not clean_words:
        return empty_res

    full_text = "".join(pieces)
    enc = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_tensors=None,
    )
    text_ids: List[int] = enc["input_ids"]
    offsets: List[Tuple[int, int]] = enc["offset_mapping"]
    if not text_ids:
        return empty_res

    bos_id = _resolve_bos_id(tokenizer)
    device = next(model.parameters()).device
    inv_ln2 = 1.0 / math.log(2.0)
    max_pos = int(getattr(getattr(model, "config", None), "max_position_embeddings", 2048) or 2048)
    max_win = max(64, min(1024, max_pos - 1))
    stride = max(32, max_win // 2)

    n_tok = len(text_ids)
    token_bits = np.zeros(n_tok, dtype=np.float64)
    eow_bits_before = np.zeros(n_tok, dtype=np.float64) if apply_bow_correction else None
    eow_bits_after_last = 0.0
    bow_mask_cpu = None
    bow_enabled = apply_bow_correction

    with torch.inference_mode():
        bow_mask = None
        start = 0
        scored_until = 0
        while scored_until < n_tok:
            end = min(n_tok, start + max_win)
            win_ids = text_ids[start:end]
            prefix = [bos_id] if start == 0 else []
            inp = torch.tensor([prefix + win_ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp, use_cache=False).logits[0]  # [L, V]

            if bow_enabled and bow_mask is None:
                bow_mask = _get_bow_mask(tokenizer, logits.shape[-1], device)
                if not bool(bow_mask.any().item()):
                    bow_enabled = False
                    eow_bits_before = None
                else:
                    bow_mask_cpu = bow_mask.cpu().numpy()

            local_from = (scored_until - start) if start > 0 else 0
            logit_start = local_from if start == 0 else max(0, local_from - 1)
            target_start = local_from if start == 0 else (logit_start + 1)
            n_slice = len(win_ids) - target_start

            # Slice FP32 log_softmax in 256-token sub-chunks -> 10x lower peak VRAM on long clips.
            for off in range(0, n_slice, 256):
                take = min(256, n_slice - off)
                sc = logits[logit_start + off : logit_start + off + take].float()
                tg = torch.tensor(win_ids[target_start + off : target_start + off + take], dtype=torch.long, device=device)
                lp = F.log_softmax(sc, dim=-1)
                row_idx = torch.arange(take, device=device)
                g_pos = start + target_start + off
                token_bits[g_pos : g_pos + take] = (-lp[row_idx, tg] * inv_ln2).cpu().numpy()
                if bow_enabled and bow_mask is not None and eow_bits_before is not None:
                    eow_bits_before[g_pos : g_pos + take] = (-torch.logsumexp(lp[:, bow_mask], dim=-1) * inv_ln2).cpu().numpy()
                del sc, tg, lp

            if end == n_tok and bow_enabled and bow_mask is not None:
                last_lp = F.log_softmax(logits[-1, :].float(), dim=-1)
                eow_bits_after_last = float((-torch.logsumexp(last_lp[bow_mask], dim=-1) * inv_ln2).item())
                del last_lp

            del logits, inp
            scored_until = end
            if scored_until < n_tok:
                start = max(0, end - stride)

    # Exact partition alignment: standalone whitespace tokens attach to the FOLLOWING word.
    word_tok_idxs: List[List[int]] = [[] for _ in clean_words]
    w_ptr = 0
    for k, (ts, _te) in enumerate(offsets):
        while w_ptr < len(char_spans) - 1 and ts >= char_spans[w_ptr][1]:
            w_ptr += 1
        word_tok_idxs[w_ptr].append(k)

    word_records: List[Dict[str, Any]] = []
    n_words = len(clean_words)
    for i, w in enumerate(clean_words):
        idxs = word_tok_idxs[i]
        raw_b = float(sum(token_bits[k] for k in idxs))
        corr_b = raw_b
        if bow_enabled and idxs and bow_mask_cpu is not None and eow_bits_before is not None:
            k_first = idxs[0]
            if i > 0 and bow_mask_cpu[text_ids[k_first]]:
                corr_b -= float(eow_bits_before[k_first])
            if i < n_words - 1 and word_tok_idxs[i + 1]:
                k_next = word_tok_idxs[i + 1][0]
                if bow_mask_cpu[text_ids[k_next]]:
                    corr_b += float(eow_bits_before[k_next])
            elif i == n_words - 1:
                corr_b += eow_bits_after_last
            corr_b = max(0.0, corr_b)

        if not math.isfinite(corr_b):
            corr_b = max(0.0, raw_b if math.isfinite(raw_b) else 0.0)
        word_records.append(
            {
                **w,
                "n_subtokens": len(idxs),
                "surprisal_bits_raw": round(raw_b if math.isfinite(raw_b) else 0.0, 4),
                "surprisal_bits": round(corr_b, 4),
            }
        )

    per_sec_bits = np.zeros(t_sec, dtype=np.float64)
    for wr in word_records:
        per_sec_bits[min(t_sec - 1, max(0, int(wr["start"])))] += wr["surprisal_bits"]

    hook_vals = [wr["surprisal_bits"] for wr in word_records if wr["start"] <= 3.0]
    # Unbiased bits/sec mean per 2s window (fixes half-width final-bin spike on odd durations)
    win2s = [float(per_sec_bits[t : t + 2].mean()) for t in range(0, t_sec, 2)]
    win_mean = float(np.mean(win2s)) if win2s else 0.0
    win_std = float(np.std(win2s)) if len(win2s) > 1 else 0.0

    t_mid_start, t_end_start = 0.15 * duration_s, 0.85 * duration_s
    mid_vals = [wr["surprisal_bits"] for wr in word_records if t_mid_start <= wr["start"] < t_end_start]
    end_vals = [wr["surprisal_bits"] for wr in word_records if wr["start"] >= t_end_start]
    if len(word_records) < 3 or not end_vals:
        payoff_spike = 1.0
    else:
        base_vals = mid_vals or [wr["surprisal_bits"] for wr in word_records if wr["start"] < t_end_start] or [wr["surprisal_bits"] for wr in word_records]
        base_p90 = max(1.0, float(np.percentile(base_vals, 90)))
        payoff_spike = float(np.clip(float(np.max(end_vals)) / base_p90, 0.0, 4.0))

    return {
        "words": word_records,
        "surprisal_per_sec": [round(float(x), 3) for x in per_sec_bits],
        "has_speech": True,
        "features": {
            "hook_surprisal_mean_0_3s": round(float(np.mean(hook_vals)) if hook_vals else 0.0, 4),
            "hook_surprisal_peak_0_3s": round(float(np.max(hook_vals)) if hook_vals else 0.0, 4),
            "surprisal_entropy_rate_bps": round(float(per_sec_bits.sum() / max(1.0, duration_s)), 4),
            "surprisal_burstiness_cv": round(win_std / max(1e-6, win_mean), 4),
            "payoff_surprisal_spike_last15": round(payoff_spike, 4),
        },
    }


# --- Puzzle 2: Staggered Open-Loop Curiosity Debt & Re-Contextualization Loop ---

OPEN_LOOP_SYSTEM_PROMPT = """You are a ruthless narrative-physics parser for short-form video scripts.
Extract ONLY genuine OPEN LOOPS (concrete unresolved questions, teased payoffs, contrarian claims awaiting proof, or mysteries opened in the viewer's mind).
Do NOT label generic topic introductions or filler statements as open loops.
Copy ALL quotes VERBATIM in the exact original language and script of the transcript; NEVER translate quotes.
Stakes rubric (1-5):
  1 = mild trivia curiosity
  2 = tactical tip / minor surprise
  3 = concrete financial, career, health, or social stakes
  4 = strong contrarian reversal or high-cost mistake reveal
  5 = visceral identity/existential/dramatic stakes or shocking reveal
Return STRICT JSON ONLY matching this schema (use real timestamps from the transcript):
{
  "open_loops": [
    {
      "id": "L1",
      "opened_at_s": <float_sec>,
      "closed_at_s": <float_sec_or_null>,
      "stakes_1_to_5": <int_1_to_5>,
      "loop_type": "macro_hook | micro_curiosity | contrarian_claim | mystery_reveal | payoff_tease",
      "opening_quote": "<exact 3-10 word substring from transcript>",
      "closing_quote": "<exact 3-10 word substring where resolved, or null>",
      "question_summary": "<=12 word implicit question in viewer's head"
    }
  ],
  "recontextualization": {
    "syntactic_wrap_seamless": false,
    "meaning_flip_reframe": false,
    "dead_outro_detected": false,
    "rationale": "<1 short sentence>"
  }
}"""

_DEAD_OUTRO_RE = _compile_unicode_phrase_re(
    [
        r"like and subscribe", r"follow for more", r"comment below",
        r"let me know in the comments", r"hit the bell", r"thanks for watching",
        r"hope this helped", r"subscribe for more",
        # Hinglish / Hindi Devanagari
        r"channel ko subscribe", r"follow kar lo", r"video pasand aaye",
        r"comment karke batao", r"bell icon dabao",
        r"लाइक और सब्सक्राइब", r"कमेंट में बताओ", r"फॉलो कर लो",
        # Spanish
        r"sígueme para más", r"sigueme para mas", r"dale like y suscríbete",
        r"comenta abajo", r"gracias por ver",
    ]
)


def format_timestamped_transcript(whisper_words: List[Dict[str, Any]], chunk_s: float = 2.5) -> str:
    if not whisper_words:
        return ""
    lines, buf, t0, t1 = [], [], float(whisper_words[0]["start"]), float(whisper_words[0]["end"])
    for w in whisper_words:
        ws, we = float(w["start"]), float(w["end"])
        if buf and (ws - t0 >= chunk_s or buf[-1].endswith((".", "?", "!", "।"))):
            lines.append(f"[{t0:.1f}s-{t1:.1f}s] {' '.join(buf)}")
            buf, t0 = [], ws
        buf.append(str(w["word"]).strip())
        t1 = we
    if buf:
        lines.append(f"[{t0:.1f}s-{t1:.1f}s] {' '.join(buf)}")
    return "\n".join(lines)


def _snap_quote_timestamp(
    quote: Optional[str],
    llm_ts: Optional[Any],
    whisper_words: List[Dict[str, Any]],
    duration_s: float,
    min_ts: float = 0.0,
) -> Optional[float]:
    """Unicode-aware fuzzy timestamp snapper with proximity tie-breaking (protects callback loops!)."""
    llm_val = _parse_float_ts(llm_ts)
    if llm_val is None and not quote:
        return None
    if quote and whisper_words:
        q_toks = _unicode_tokenize(quote)
        if len(q_toks) >= 2:
            flat_toks: List[Tuple[str, int]] = []
            for w_idx, w in enumerate(whisper_words):
                for tok in _unicode_tokenize(str(w.get("word", ""))):
                    flat_toks.append((tok, w_idx))
            win = len(q_toks)
            if flat_toks:
                q_set = set(q_toks)
                best_key = (-1.0, -1e9)
                best_w_idx = -1
                for i in range(max(1, len(flat_toks) - win + 1)):
                    w_start_idx = flat_toks[i][1]
                    t_cand = float(whisper_words[w_start_idx]["start"])
                    if t_cand < min_ts:
                        continue
                    seg = {t for t, _ in flat_toks[i : i + win]}
                    score = len(q_set & seg) / max(1, len(q_set | seg))
                    if score < 0.45:
                        continue
                    # Break near-ties (within 0.05 Jaccard) toward llm_val so callback closings don't collapse to 0s!
                    prox = -abs(t_cand - llm_val) / max(1.0, duration_s) if llm_val is not None else 0.0
                    cand_key = (round(score, 2), prox)
                    if cand_key > best_key:
                        best_key = cand_key
                        best_w_idx = w_start_idx
                if best_w_idx >= 0:
                    snapped = float(whisper_words[best_w_idx]["start"])
                    if llm_val is None or abs(snapped - llm_val) > 1.5:
                        return round(min(duration_s, max(0.0, snapped)), 2)
    return None if llm_val is None else round(min(duration_s, max(0.0, llm_val)), 2)


def compute_curiosity_debt_curves(
    loops: Sequence[Dict[str, Any]],
    duration_s: float,
    half_life_s: float = 20.0,
) -> Dict[str, Any]:
    """Pure deterministic physics for Curiosity Debt, Zero-Exit-Ramps, Staggered Handoff, and PCR."""
    t_len = max(1, int(math.ceil(max(0.1, duration_s))))
    debt = np.zeros(t_len, dtype=np.float64)
    eff_debt = np.zeros(t_len, dtype=np.float64)

    norm_loops: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(loops):
        a = max(0.0, min(float(t_len), _parse_float_ts(raw.get("opened_at_s")) or 0.0))
        b_raw = _parse_float_ts(raw.get("closed_at_s"))
        b = float(t_len) if b_raw is None else max(0.0, min(float(t_len), b_raw))
        if b <= a:
            b = min(float(t_len), a + 1.0)
        stakes = _parse_stakes(raw.get("stakes_1_to_5"), default=2)
        lid = str(raw.get("id") or f"L{idx + 1}").strip()
        if lid in seen_ids:
            lid = f"{lid}_{idx + 1}"
        seen_ids.add(lid)
        norm_loops.append(
            {
                "id": lid,
                "opened_at_s": round(a, 2),
                "closed_at_s": None if b_raw is None else round(b, 2),
                "stakes_1_to_5": stakes,
                "loop_type": str(raw.get("loop_type", "micro_curiosity")),
                "opening_quote": str(raw.get("opening_quote", "")),
                "closing_quote": raw.get("closing_quote"),
                "question_summary": str(raw.get("question_summary", ""))[:120],
            }
        )
        # Bin-overlap activation (>=0.25s in second t) eliminates 0.1s breath gaps & t=0.4s misses.
        for t in range(t_len):
            ov = max(0.0, min(b, t + 1.0) - max(a, float(t)))
            if ov >= 0.25:
                debt[t] += stakes
                eff_debt[t] += stakes * (2.0 ** (-max(0.0, (t + 0.5) - a) / half_life_s))

    # Scaled danger corridor (no inverted corridor on 2s-5s ultra-short clips!)
    if duration_s >= 6.0:
        corr_start = 2
        corr_end = int(math.floor(duration_s)) - 3
    else:
        corr_start = max(1, int(math.floor(0.25 * duration_s)))
        corr_end = int(math.floor(0.75 * duration_s)) - 1

    if corr_end < corr_start:
        violations: List[int] = []
        zero_exit_ramp_ratio = 0.0
        mc_lo, mc_hi = duration_s + 1.0, -1.0  # empty
    else:
        upper = min(t_len, corr_end + 1)
        violations = [t for t in range(corr_start, upper) if debt[t] == 0]
        zero_exit_ramp_ratio = len(violations) / max(1, upper - corr_start)
        mc_lo, mc_hi = float(corr_start), float(corr_end)

    intervals: List[List[int]] = []
    max_streak = 0
    if violations:
        s_run = prev = violations[0]
        for t in violations[1:]:
            if t == prev + 1:
                prev = t
            else:
                intervals.append([s_run, prev + 1])
                max_streak = max(max_streak, prev - s_run + 1)
                s_run = prev = t
        intervals.append([s_run, prev + 1])
        max_streak = max(max_streak, prev - s_run + 1)

    mid_closures = [
        (i, lp) for i, lp in enumerate(norm_loops)
        if lp["closed_at_s"] is not None and mc_lo <= lp["closed_at_s"] <= mc_hi
    ]
    if mid_closures:
        overlapped = sum(
            1
            for i, lp in mid_closures
            if any(
                j != i
                and other["opened_at_s"] < lp["closed_at_s"] < (other["closed_at_s"] if other["closed_at_s"] is not None else float(t_len))
                for j, other in enumerate(norm_loops)
            )
        )
        staggered_handoff_score = overlapped / len(mid_closures)
    else:
        staggered_handoff_score = (
            1.0
            if any(lp["opened_at_s"] <= 3.0 and (lp["closed_at_s"] is None or lp["closed_at_s"] >= 0.85 * duration_s) for lp in norm_loops)
            else 0.0
        )

    w_mid_start, w_end_start = 0.15 * duration_s, 0.85 * duration_s
    r_mid = sum(lp["stakes_1_to_5"] for lp in norm_loops if lp["closed_at_s"] is not None and w_mid_start <= lp["closed_at_s"] < w_end_start)
    r_end = sum(lp["stakes_1_to_5"] for lp in norm_loops if lp["closed_at_s"] is not None and lp["closed_at_s"] >= w_end_start)
    rho_mid = r_mid / max(0.5, 0.70 * duration_s)
    rho_end = r_end / max(0.25, 0.15 * duration_s)
    eps = 0.05
    pcr = (rho_end + eps) / (rho_mid + eps)

    return {
        "open_loops": norm_loops,
        "curiosity_debt": [round(float(x), 2) for x in debt],
        "effective_curiosity_debt": [round(float(x), 2) for x in eff_debt],
        "zero_exit_ramp_violations": violations,
        "zero_exit_ramp_intervals": intervals,
        "max_dead_zone_streak_s": int(max_streak),
        "payoff_compression_ratio": round(float(pcr), 4),
        "mean_curiosity_debt": round(float(np.mean(debt)), 4),
        "zero_exit_ramp_ratio": round(float(zero_exit_ramp_ratio), 4),
        "staggered_handoff_score": round(float(staggered_handoff_score), 4),
        "log_payoff_compression_ratio": round(float(math.log1p(pcr)), 4),
    }


def compute_wrap_surprisal_gain(
    head_text: str,
    tail_text: str,
    base_model: Any,
    base_tokenizer: Any,
    frame0_vlm_caption: str = "",
    frame_end_vlm_caption: str = "",
) -> Tuple[float, float]:
    """Symmetric exact-token conditional MI gain (spoken only!) + head-tail cosine sim (with VLM captions)."""
    import torch
    import torch.nn.functional as F

    if base_model is None or base_tokenizer is None:
        return 0.0, 0.0
    h_spoken = str(head_text or "").strip()
    t_spoken = str(tail_text or "").strip()
    h_sem = f"{h_spoken} {frame0_vlm_caption}".strip()
    t_sem = f"{t_spoken} {frame_end_vlm_caption}".strip()
    if not (h_spoken and t_spoken) and not (h_sem and t_sem):
        return 0.0, 0.0

    device = next(base_model.parameters()).device
    bos_id = _resolve_bos_id(base_tokenizer)
    inv_ln2 = 1.0 / math.log(2.0)

    delta_bits = 0.0
    cos_sim = 0.0
    with torch.inference_mode():
        # 1) Exact symmetric wrap PMI on PURE spoken text (never polluted by VLM captions!)
        if h_spoken and t_spoken:
            # Score IDENTICAL `join_ids` in both unconditional and tail-conditioned branches.
            join_ids = base_tokenizer(" " + h_spoken, add_special_tokens=False)["input_ids"][:128]
            tail_ids = base_tokenizer(t_spoken, add_special_tokens=False)["input_ids"][-128:]
            if join_ids and tail_ids:
                tgt = torch.tensor(join_ids, dtype=torch.long, device=device)
                inp_u = torch.tensor([[bos_id] + join_ids], dtype=torch.long, device=device)
                logits_u = base_model(input_ids=inp_u, use_cache=False).logits[0, :-1, :].float()
                s_uncond = float(F.cross_entropy(logits_u, tgt).item() * inv_ln2)

                inp_c = torch.tensor([[bos_id] + tail_ids + join_ids], dtype=torch.long, device=device)
                start_pos = 1 + len(tail_ids)
                logits_c = base_model(input_ids=inp_c, use_cache=False).logits[0, start_pos - 1 : -1, :].float()
                s_cond = float(F.cross_entropy(logits_c, tgt).item() * inv_ln2)
                val = s_uncond - s_cond
                delta_bits = val if math.isfinite(val) else 0.0

        # 2) Semantic resonance cosine similarity (spoken + optional VLM boundary captions)
        if h_sem and t_sem:
            hid = base_tokenizer(h_sem, add_special_tokens=False)["input_ids"][:160]
            tid = base_tokenizer(t_sem, add_special_tokens=False)["input_ids"][:160]
            if hid and tid:
                oh = base_model(input_ids=torch.tensor([[bos_id] + hid], dtype=torch.long, device=device), output_hidden_states=True, use_cache=False)
                ot = base_model(input_ids=torch.tensor([[bos_id] + tid], dtype=torch.long, device=device), output_hidden_states=True, use_cache=False)
                eh = F.normalize(oh.hidden_states[-1][0, 1:, :].float().mean(dim=0), dim=-1)
                et = F.normalize(ot.hidden_states[-1][0, 1:, :].float().mean(dim=0), dim=-1)
                cs = float(torch.dot(eh, et).item())
                cos_sim = cs if math.isfinite(cs) else 0.0

    return delta_bits, cos_sim


def analyze_curiosity_debt_and_loop(
    whisper_words: List[Dict[str, Any]],
    duration_s: float,
    llm_backend: LLMBackend,
    base_model: Any = None,
    base_tokenizer: Any = None,
    frame0_vlm_caption: str = "",
    frame_end_vlm_caption: str = "",
    precomputed_wrap: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Full LLM-extracted + Whisper-snapped Curiosity Debt & Tri-Signal Loop analysis."""
    # Short-circuit silent / <2-word videos to eliminate wasted LLM hallucinations!
    if not whisper_words or len(whisper_words) < 2:
        curves = compute_curiosity_debt_curves([], duration_s=duration_s)
        cos_ht = 0.0
        if precomputed_wrap is not None:
            _, cos_ht = precomputed_wrap
        elif frame0_vlm_caption and frame_end_vlm_caption and base_model is not None:
            _, cos_ht = compute_wrap_surprisal_gain("", "", base_model, base_tokenizer, frame0_vlm_caption, frame_end_vlm_caption)
        return {
            **curves,
            "skipped_reason": "no_speech_transcript",
            "recontextualization_loop_score": 0.0,
            "recontextualization_debug": {
                "delta_wrap_bits": 0.0,
                "cos_head_tail": round(cos_ht, 3),
                "c_syn": 0.0,
                "c_sem": 0.0,
                "c_rectx": 0.0,
                "syntactic_wrap_seamless": False,
                "meaning_flip_reframe": False,
                "dead_outro_detected": False,
                "rationale": "Silent/visual-only clip — verbal loop extraction skipped.",
            },
            "features": {
                "mean_curiosity_debt": 0.0,
                "zero_exit_ramp_ratio": 0.0,
                "staggered_handoff_score": 0.0,
                "log_payoff_compression_ratio": round(math.log1p(1.0), 4),
                "recontextualization_loop_score": 0.0,
            },
        }

    transcript_ts = format_timestamped_transcript(whisper_words)
    # Disjoint head/tail windows (prevents verbatim repetition 95/100 score bug on 2s-6s clips!)
    if duration_s >= 6.0:
        head_words = [w for w in whisper_words if float(w["start"]) <= 2.5]
        tail_words = [w for w in whisper_words if float(w["end"]) >= duration_s - 3.5 and float(w["start"]) > 2.5]
    else:
        mid = len(whisper_words) // 2
        head_words = whisper_words[:mid]
        tail_words = whisper_words[mid:]
    head_text = " ".join(str(w["word"]).strip() for w in head_words)
    tail_text = " ".join(str(w["word"]).strip() for w in tail_words)

    user_prompt = (
        f"VIDEO DURATION: {duration_s:.1f}s\n"
        f"FIRST 2.5s TEXT: {head_text}\n"
        f"FINAL 3.5s TEXT: {tail_text}\n"
        + (f"FRAME 0 VISUAL: {frame0_vlm_caption}\n" if frame0_vlm_caption else "")
        + (f"FINAL FRAME VISUAL: {frame_end_vlm_caption}\n" if frame_end_vlm_caption else "")
        + f"\nTIMESTAMPED TRANSCRIPT:\n{transcript_ts}\n\nOutput strict JSON only."
    )
    raw = llm_backend.generate_json_batch([(OPEN_LOOP_SYSTEM_PROMPT, user_prompt)], max_new_tokens=900, temperature=0.35)[0]

    snapped_loops: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw.get("open_loops", []) or []):
        if not isinstance(item, dict):
            continue
        op = _snap_quote_timestamp(item.get("opening_quote"), item.get("opened_at_s", 0.0), whisper_words, duration_s)
        if op is None:
            continue
        cl = _snap_quote_timestamp(
            item.get("closing_quote"),
            item.get("closed_at_s"),
            whisper_words,
            duration_s,
            min_ts=op + 0.25,  # Prevents callback closing phrases from collapsing back to Frame 0!
        )
        if cl is not None and cl <= op + 0.5:
            cl = min(duration_s, round(op + 1.0, 2))
        snapped_loops.append(
            {
                "id": item.get("id") or f"L{idx + 1}",
                "opened_at_s": op,
                "closed_at_s": cl,
                "stakes_1_to_5": _parse_stakes(item.get("stakes_1_to_5"), default=2),
                "loop_type": str(item.get("loop_type", "micro_curiosity")),
                "opening_quote": str(item.get("opening_quote", "")),
                "closing_quote": item.get("closing_quote"),
                "question_summary": str(item.get("question_summary", ""))[:120],
            }
        )

    rectx_raw = raw.get("recontextualization") or {}
    syn_wrap = bool(rectx_raw.get("syntactic_wrap_seamless", False))
    meaning_flip = bool(rectx_raw.get("meaning_flip_reframe", False))
    dead_outro = bool(rectx_raw.get("dead_outro_detected", False)) or bool(_DEAD_OUTRO_RE.search(tail_text))
    rationale = str(rectx_raw.get("rationale", ""))

    curves = compute_curiosity_debt_curves(snapped_loops, duration_s=duration_s)

    if duration_s < 5.0:
        delta_wrap_bits, cos_head_tail = 0.0, 0.0
    elif precomputed_wrap is not None:
        delta_wrap_bits, cos_head_tail = precomputed_wrap
    else:
        delta_wrap_bits, cos_head_tail = compute_wrap_surprisal_gain(
            head_text=head_text,
            tail_text=tail_text,
            base_model=base_model,
            base_tokenizer=base_tokenizer,
            frame0_vlm_caption=frame0_vlm_caption,
            frame_end_vlm_caption=frame_end_vlm_caption,
        )

    if duration_s < 5.0 or not (head_text.strip() and tail_text.strip()):
        c_syn = 0.0
        c_sem = 0.0
    else:
        c_syn = 1.0 / (1.0 + math.exp(-1.2 * (delta_wrap_bits - 0.5)))
        c_sem = float(np.clip((cos_head_tail - 0.35) / 0.55, 0.0, 1.0))

    c_rectx = float(np.clip(0.55 * float(meaning_flip) + 0.45 * float(syn_wrap) - 0.50 * float(dead_outro), 0.0, 1.0))
    loop_score = 100.0 * float(np.clip(0.35 * c_syn + 0.25 * c_sem + 0.40 * c_rectx - 0.25 * float(dead_outro), 0.0, 1.0))

    return {
        **curves,
        "recontextualization_loop_score": round(loop_score, 2),
        "recontextualization_debug": {
            "delta_wrap_bits": round(delta_wrap_bits, 3),
            "cos_head_tail": round(cos_head_tail, 3),
            "c_syn": round(c_syn, 3),
            "c_sem": round(c_sem, 3),
            "c_rectx": round(c_rectx, 3),
            "syntactic_wrap_seamless": syn_wrap,
            "meaning_flip_reframe": meaning_flip,
            "dead_outro_detected": dead_outro,
            "rationale": rationale,
        },
        "features": {
            "mean_curiosity_debt": curves["mean_curiosity_debt"],
            "zero_exit_ramp_ratio": curves["zero_exit_ramp_ratio"],
            "staggered_handoff_score": curves["staggered_handoff_score"],
            "log_payoff_compression_ratio": curves["log_payoff_compression_ratio"],
            "recontextualization_loop_score": round(loop_score, 2),
        },
    }


# --- Puzzle 3: Anti-Sycophancy 12-Persona Tail Council & Loop 1 Concept Killer ---

PERSONA_COUNCIL: List[Dict[str, Any]] = [
    {"id": "P01_1am_doomscroller", "core": True, "profile": "Exhausted 1 AM bed-scroller. Zero patience for throat-clearing, intros, or lecture tone. Swipes in <2s if the opening doesn't jolt curiosity."},
    {"id": "P02_cynical_expert", "core": True, "profile": "10-year cynical veteran in {niche}. Hates guru platitudes and recycled tips. Stays ONLY for genuinely novel mechanisms, concrete numbers, or claims worth fact-checking/debating in comments."},
    {"id": "P03_status_sharer", "core": True, "profile": "High-taste curator who DM-sends clips to sharp friends/colleagues ONLY if forwarding makes them look smart, witty, or early to an insight."},
    {"id": "P04_inside_joke_tagger", "core": True, "profile": "Sends Reels to a best friend, partner, or group chat ('literally us', 'stop doing this'). Triggers ONLY on hyper-specific relatable mirrors or painful callouts."},
    {"id": "P05_contrarian_nitpicker", "core": True, "profile": "Actively hunts for edge cases, oversimplifications, or spicy claims in {niche} to argue against in comments."},
    {"id": "P06_time_starved_skimmer", "core": False, "profile": "Busy operator watching at low volume between meetings. Drops instantly on fluff, filler pauses, or delayed setup with no stakes."},
    {"id": "P07_ambitious_novice", "core": False, "profile": "Beginner in {niche} looking for a concrete shortcut or 'aha' mental model they can actually execute today. Confused by unexplained insider jargon."},
    {"id": "P08_skeptical_buyer", "core": False, "profile": "Allergic to AI-sounding scripts, fake urgency, and guru sales funnels. Swipes immediately at any whiff of generic marketing copy."},
    {"id": "P09_aesthetic_vibe_judge", "core": False, "profile": "Hyper-sensitive to authenticity, rhythm, and pacing energy. Swipes away if delivery feels sterile, robotic, or try-hard."},
    {"id": "P10_tribal_insider", "core": False, "profile": "Deep inside {niche} subculture. Ignites with DM-sends or comments when a taboo truth or unspoken niche frustration is named bluntly."},
    {"id": "P11_pragmatic_saver", "core": False, "profile": "Almost never comments. Only DM-sends to a partner/teammate when a specific concrete tool, formula, or actionable playbook is shown."},
    {"id": "P12_cold_fyp_rubbernecker", "core": True, "profile": "Cold FYP/Explore viewer who does NOT follow {niche}. Represents viral breakout reach. Stays ONLY if human stakes or curiosity transcend niche jargon."},
]

_GENERIC_DM_RE = _compile_unicode_phrase_re(
    [
        r"check this out", r"watch this", r"see this", r"look at this",
        r"so true", r"this is (?:so )?(?:cool|great|good|amazing|interesting|fire|wild|crazy|insane)",
        r"thought of you", r"good point", r"great (?:advice|tip|tips|video|point)",
        r"super helpful", r"interesting video", r"you need to (?:see|watch)",
        r"worth watching", r"love this", r"had to share", r"mind blown",
        r"watch till the end", r"sending this to you",
        # Hinglish / Hindi Devanagari
        r"bhai ye dekh", r"yaar ye dekh", r"sahi baat hai", r"bahut badhiya", r"mast video",
        r"भाई ये देख", r"बहुत बढ़िया", r"सही बात है",
        # Spanish
        r"mira esto", r"muy cierto", r"tienes que ver esto",
    ]
)

_STOPWORDS = {
    # English
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "to", "of", "in",
    "on", "for", "with", "that", "this", "it", "you", "your", "my", "we", "our", "they",
    "bro", "dude", "literally", "actually", "just", "like", "really", "very", "so", "too",
    "not", "do", "dont", "be", "have", "has", "about", "what", "why", "how", "when",
    # Hinglish
    "hai", "hain", "tha", "thi", "aur", "yaar", "bhai", "yeh", "woh", "kya", "mein",
    "hum", "aap", "tum", "nahi", "bhi", "ko", "ka", "ki", "ke", "se", "par", "toh", "kar", "karo",
    # Hindi Devanagari
    "है", "हैं", "और", "यह", "वह", "क्या", "में", "को", "का", "की", "के", "से", "पर", "नहीं", "भी", "भाई", "यार",
    # Spanish
    "que", "los", "las", "una", "uno", "por", "para", "con", "pero", "como", "esto", "esta", "ese", "muy", "mas", "más", "del", "son",
}

PERSONA_SYS_TEMPLATE = """You are roleplaying ONE brutally realistic viewer on Instagram Reels / YouTube Shorts.
PERSONA: {persona_id} — {profile}

ANTI-SYCOPHANCY BASE-RATE LAW (STRICT):
- On real feeds, ~75-85% of viewers swipe away early, >95% NEVER DM-send, and >98% NEVER comment.
- Do NOT be polite. Default to swiping early and would_dm_send = 0.
- Set would_dm_send = 1 ONLY if you can write a hyper-specific, natural 3-7 word text (in the video's language) referencing a concrete detail from this video. Generic texts like "check this out" or "so true" are FORBIDDEN.
- Copy comment_trigger_quote VERBATIM in the exact original language and script of the transcript; never translate quotes.

Output STRICT JSON ONLY:
{{
  "persona_id": "{persona_id}",
  "swipe_timestamp_s": <float_sec_or_null>,
  "swipe_reason": "<specific moment that lost interest, or null if finished 100%>",
  "would_dm_send": <0_or_1>,
  "dm_recipient": "coworker | best_friend | partner | group_chat | null",
  "dm_message": "<3-7 word specific text or null>",
  "comment_trigger_quote": "<verbatim quote or null>",
  "comment_draft": "<short reply or null>",
  "emotional_arousal_neg2_to_pos2": <int_neg2_to_pos2>
}}"""


def verify_dm_send(
    raw_dm_flag: Any,
    dm_message: Optional[str],
    swipe_ts: Optional[float],
    duration_s: float,
    transcript_text: str,
) -> Tuple[int, Optional[str]]:
    """Unicode-aware anti-sycophancy gate: revokes generic, malformed, or early-bounce DMs."""
    if _parse_binary_flag(raw_dm_flag) != 1:
        return 0, None
    if not dm_message or not isinstance(dm_message, str):
        return 0, "missing_dm_message"
    msg = dm_message.strip().strip('"').strip("'")
    n_units, is_cjk = _count_dm_units(msg)
    if is_cjk:
        if not (5 <= n_units <= 20):
            return 0, f"cjk_chars_{n_units}_outside_5_20"
    else:
        if not (3 <= n_units <= 7):
            return 0, f"word_count_{n_units}_outside_3_7"
    if _GENERIC_DM_RE.search(msg):
        return 0, "generic_slop_phrase"
    if swipe_ts is not None and swipe_ts < min(3.0, 0.25 * duration_s):
        return 0, "bounced_too_early"

    msg_toks = _unicode_tokenize(msg)
    tx_toks = _unicode_tokenize(transcript_text)
    msg_content = {w for w in msg_toks if len(w) >= (2 if is_cjk else 3) and w not in _STOPWORDS}
    tx_content = {w for w in tx_toks if len(w) >= (2 if is_cjk else 3) and w not in _STOPWORDS}
    if len(msg_content) < 2 and not (msg_content & tx_content):
        return 0, "low_specificity_content"
    return 1, None


def verify_comment_quote(quote: Optional[str], transcript_text: str) -> Optional[str]:
    """Contiguous sliding-window Unicode Jaccard >= 0.45 + non-stopword match (blocks stopword hallucinations)."""
    if not quote or not isinstance(quote, str):
        return None
    q_toks = _unicode_tokenize(quote)
    if len(q_toks) < 2:
        return None
    t_toks = _unicode_tokenize(transcript_text)
    if not t_toks:
        return None

    q_set = set(q_toks)
    q_content = {w for w in q_set if w not in _STOPWORDS}
    t_content = {w for w in t_toks if w not in _STOPWORDS}
    if q_content and not (q_content & t_content):
        return None

    win = len(q_toks)
    best_j = 0.0
    for i in range(max(1, len(t_toks) - win + 1)):
        seg = set(t_toks[i : i + win])
        j = len(q_set & seg) / max(1, len(q_set | seg))
        if j > best_j:
            best_j = j
    return quote.strip() if best_j >= 0.45 else None


def run_12_persona_tail_simulator(
    whisper_words: List[Dict[str, Any]],
    duration_s: float,
    niche: str,
    llm_backend: LLMBackend,
    visual_summary: str = "",
) -> Dict[str, Any]:
    """Isolated batched 12-persona adversarial council computing tail-variance metrics."""
    from scipy.stats import kurtosis, skew

    # Detect whether visual_summary actually contains substance (not empty boilerplate)
    has_visual = bool(visual_summary and re.search(r"Frame0:\s*\S+", visual_summary) and "Frame0:  |" not in visual_summary)
    if (not whisper_words or len(whisper_words) < 2) and not has_visual:
        return {
            "personas": [],
            "skipped_reason": "no_speech_transcript",
            "tail_dm_send_rate": 0.0,
            "dm_generic_rejection_rate": 0.0,
            "polarization_variance": {
                "arousal_std": 0.0,
                "sarle_bimodality_bc": 0.0,
                "is_bimodal_r0_signal": False,
                "extreme_tail_fraction": 0.0,
            },
            "median_survival_s": round(duration_s * 0.5, 2),
            "p25_early_drop_s": round(duration_s * 0.5, 2),
            "completion_rate_sim": 0.0,
            "comment_loop_bait_score": 0.0,
            "features": {
                "tail_dm_send_rate": 0.0,
                "polarization_arousal_std": 0.0,
                "p25_survival_ratio": 0.5,
                "comment_loop_bait_score": 0.0,
            },
        }

    if whisper_words and len(whisper_words) >= 2:
        transcript_ts = format_timestamped_transcript(whisper_words)
        plain_text = " ".join(str(w["word"]).strip() for w in whisper_words)
    else:
        transcript_ts = "[VISUAL-ONLY CLIP — NO SPOKEN AUDIO]"
        plain_text = visual_summary

    prompts = [
        (
            PERSONA_SYS_TEMPLATE.format(persona_id=p["id"], profile=p["profile"].format(niche=niche)),
            (
                f"NICHE: {niche}\nDURATION: {duration_s:.1f}s\n"
                + (f"VISUAL CONTEXT: {visual_summary}\n" if visual_summary else "")
                + f"TRANSCRIPT:\n{transcript_ts}\n\nReact strictly in character as JSON."
            ),
        )
        for p in PERSONA_COUNCIL
    ]
    raw_outputs = llm_backend.generate_json_batch(prompts, max_new_tokens=220, temperature=0.7)

    verified_rows: List[Dict[str, Any]] = []
    raw_dm_claims = 0
    rejected_dm_claims = 0
    quote_timestamps: List[float] = []
    done_margin = min(0.5, 0.15 * max(0.5, duration_s))

    for p, out in zip(PERSONA_COUNCIL, raw_outputs):
        parsed_ts = _parse_float_ts(out.get("swipe_timestamp_s"))
        swipe_ts = None if parsed_ts is None else float(np.clip(parsed_ts, 0.1, duration_s))
        if swipe_ts is not None and swipe_ts >= duration_s - done_margin:
            swipe_ts = None

        raw_dm = _parse_binary_flag(out.get("would_dm_send"))
        raw_dm_claims += int(raw_dm == 1)
        dm_msg = out.get("dm_message")
        v_dm, rej_reason = verify_dm_send(raw_dm, dm_msg, swipe_ts, duration_s, plain_text)
        if raw_dm == 1 and v_dm == 0:
            rejected_dm_claims += 1

        v_quote = verify_comment_quote(out.get("comment_trigger_quote"), plain_text) if whisper_words else None
        if v_quote:
            q_ts = _snap_quote_timestamp(v_quote, None, whisper_words, duration_s)
            if q_ts is not None:
                quote_timestamps.append(q_ts)

        ar_f = _parse_float_ts(out.get("emotional_arousal_neg2_to_pos2"))
        arousal = int(np.clip(int(round(ar_f)) if ar_f is not None else 0, -2, 2))

        verified_rows.append(
            {
                "persona_id": p["id"],
                "swipe_timestamp_s": round(swipe_ts, 2) if swipe_ts is not None else None,
                "swipe_reason": out.get("swipe_reason"),
                "survival_s": round(duration_s if swipe_ts is None else swipe_ts, 2),
                "would_dm_send_raw": raw_dm,
                "would_dm_send": v_dm,
                "dm_rejection_reason": rej_reason,
                "dm_recipient": out.get("dm_recipient") if v_dm == 1 else None,
                "dm_message": dm_msg if v_dm == 1 else None,
                "comment_trigger_quote": v_quote,
                "comment_draft": out.get("comment_draft") if v_quote else None,
                "arousal": arousal,
            }
        )

    m_cnt = len(verified_rows)
    survivals = np.array([r["survival_s"] for r in verified_rows], dtype=np.float64)
    arousals = np.array([r["arousal"] for r in verified_rows], dtype=np.float64)

    tail_dm_send_rate = float(np.mean([r["would_dm_send"] for r in verified_rows]))
    arousal_std = float(np.std(arousals, ddof=1)) if m_cnt > 1 else 0.0
    if m_cnt > 3 and float(np.std(arousals)) > 1e-9:
        g1 = float(skew(arousals, bias=False))
        g2 = float(kurtosis(arousals, fisher=True, bias=False))
        denom = g2 + (3.0 * (m_cnt - 1) ** 2) / ((m_cnt - 2) * (m_cnt - 3))
        sarle_bc = float((g1 ** 2 + 1.0) / denom) if denom > 1e-9 else 0.0
    else:
        sarle_bc = 0.0
    extreme_tail_frac = float(np.mean(np.abs(arousals) == 2))
    # Require BOTH poles (>= +1 AND <= -1) so one-sided skew never triggers false R0 bimodality!
    is_bimodal = bool(
        math.isfinite(sarle_bc)
        and sarle_bc > 0.555
        and extreme_tail_frac >= 0.25
        and bool(np.any(arousals >= 1))
        and bool(np.any(arousals <= -1))
    )

    c_rate = float(np.mean([r["comment_trigger_quote"] is not None for r in verified_rows]))
    c_debate_rate = float(
        np.mean(
            [
                r["comment_trigger_quote"] is not None
                and (r["arousal"] <= -1 or r["persona_id"] in {"P02_cynical_expert", "P05_contrarian_nitpicker"})
                for r in verified_rows
            ]
        )
    )
    if len(quote_timestamps) >= 2:
        max_cluster = max(sum(1 for t2 in quote_timestamps if abs(t1 - t2) <= 3.0) for t1 in quote_timestamps)
        c_hotspot = max_cluster / len(quote_timestamps)
    else:
        c_hotspot = 0.0
    comment_loop_bait_score = 100.0 * float(np.clip(0.55 * c_rate + 0.30 * c_debate_rate + 0.15 * c_hotspot, 0.0, 1.0))

    median_surv = float(np.percentile(survivals, 50))
    p25_surv = float(np.percentile(survivals, 25))
    return {
        "personas": verified_rows,
        "tail_dm_send_rate": round(tail_dm_send_rate, 4),
        "dm_generic_rejection_rate": round(rejected_dm_claims / max(1, raw_dm_claims), 4),
        "polarization_variance": {
            "arousal_std": round(arousal_std, 4),
            "sarle_bimodality_bc": round(sarle_bc if math.isfinite(sarle_bc) else 0.0, 4),
            "is_bimodal_r0_signal": is_bimodal,
            "extreme_tail_fraction": round(extreme_tail_frac, 4),
        },
        "median_survival_s": round(median_surv, 2),
        "p25_early_drop_s": round(p25_surv, 2),
        "completion_rate_sim": round(float(np.mean([r["swipe_timestamp_s"] is None for r in verified_rows])), 4),
        "comment_loop_bait_score": round(comment_loop_bait_score, 2),
        "features": {
            "tail_dm_send_rate": round(tail_dm_send_rate, 4),
            "polarization_arousal_std": round(arousal_std, 4),
            "p25_survival_ratio": round(p25_surv / max(1.0, duration_s), 4),
            "comment_loop_bait_score": round(comment_loop_bait_score, 2),
        },
    }


_CLICHE_HOOK_RE = _compile_unicode_phrase_re(
    [
        r"stop scrolling", r"here are \d+", r"in today'?s video", r"did you know",
        r"you won'?t believe", r"top \d+", r"let'?s talk about", r"welcome back",
        r"if you want to",
        # Hinglish / Hindi Devanagari
        r"kya aapko pata hai", r"aaj ki video mein", r"aaj hum baat karenge",
        r"क्या आपको पता है", r"आज की वीडियो में",
        # Spanish
        r"sabías que", r"sabias que", r"en el video de hoy", r"no vas a creer",
    ],
    anchor_start=True,
)

_CONCEPT_KILL_SYS = """You are {persona_id}: {profile}
Evaluate this UNFILMED raw video concept brutally. 85% of raw ideas should be KILLED before shooting.
Return STRICT JSON ONLY:
{{
  "scroll_stop": <0_or_1>,
  "would_dm_send": <0_or_1>,
  "dm_message": "<3-7 word specific text or null>",
  "debate_spark": <0_or_1>,
  "kill_reason": "<=10 word blunt critique or strength"
}}
Rules: scroll_stop/would_dm_send/debate_spark are binary 0 or 1. would_dm_send=1 requires a specific, non-generic 3-7 word DM text."""

_PAIRWISE_DUEL_SYS = """You are a ruthless short-form growth editor. Compare Concept A vs Concept B for genuine DM-shareability and comment friction among cynical viewers. No ties.
Return STRICT JSON ONLY: {"winner": "A" or "B", "edge": "<=12 word reason winner beats loser"}"""


def compute_concept_hook_surprisals(
    concepts: Sequence[Dict[str, Any]],
    base_model: Any,
    base_tokenizer: Any,
) -> List[Optional[float]]:
    """Row-indexed hook surprisals (allows strict sequential Base LM unload before loading Qwen3-8B!)."""
    out: List[Optional[float]] = []
    for c in concepts:
        hook = str(c.get("hook_line", "")).strip()
        if base_model is not None and base_tokenizer is not None and hook:
            fake_words = [{"word": w, "start": i * 0.25, "end": (i + 1) * 0.25} for i, w in enumerate(hook.split())]
            s_res = compute_word_surprisal(fake_words, max(2.0, len(fake_words) * 0.25), base_model, base_tokenizer)
            out.append(float(s_res["features"]["hook_surprisal_mean_0_3s"]))
        else:
            out.append(None)
    return out


def run_preshoot_concept_killer(
    concepts: List[Dict[str, Any]],
    niche: str,
    llm_backend: LLMBackend,
    base_model: Any = None,
    base_tokenizer: Any = None,
    precomputed_hook_surprisals: Optional[Sequence[Optional[float]]] = None,
    greenlight_frac: float = 0.15,
) -> List[Dict[str, Any]]:
    """Loop 1: 2-stage funnel screening raw concepts before filming a single frame."""
    if not concepts:
        return []

    core_personas = [p for p in PERSONA_COUNCIL if p["core"]]
    prompts: List[Tuple[str, str]] = []
    cliche_flags: List[bool] = []
    if precomputed_hook_surprisals is not None:
        hook_surprisals = list(precomputed_hook_surprisals)
    else:
        hook_surprisals = compute_concept_hook_surprisals(concepts, base_model, base_tokenizer)

    for c in concepts:
        hook = str(c.get("hook_line", ""))
        cliche_flags.append(bool(_CLICHE_HOOK_RE.search(hook)))
        idea_txt = f"HOOK: {hook}\nPREMISE: {c.get('premise', '')}\nPAYOFF: {c.get('payoff', '')}"
        for p in core_personas:
            prompts.append(
                (
                    _CONCEPT_KILL_SYS.format(persona_id=p["id"], profile=p["profile"].format(niche=niche)),
                    f"NICHE: {niche}\n{idea_txt}\nOutput strict JSON only.",
                )
            )

    raw_batch = llm_backend.generate_json_batch(prompts, max_new_tokens=110, temperature=0.65)
    k_p = len(core_personas)
    scored: List[Dict[str, Any]] = []
    used_ids: set[str] = set()

    for idx, c in enumerate(concepts):
        raw_id = str(c.get("idea_id") or "").strip() or f"IDEA_{idx + 1:03d}"
        cid = raw_id if raw_id not in used_ids else f"{raw_id}_{idx + 1}"
        used_ids.add(cid)

        sub = raw_batch[idx * k_p : (idx + 1) * k_p]
        full_idea_txt = f"{c.get('hook_line','')} {c.get('premise','')} {c.get('payoff','')}"
        dm_hits, stops, debates, kills, dm_samples = 0, 0, 0, [], []
        for out in sub:
            stops += _parse_binary_flag(out.get("scroll_stop"))
            debates += _parse_binary_flag(out.get("debate_spark"))
            v_dm, _ = verify_dm_send(out.get("would_dm_send"), out.get("dm_message"), None, 30.0, full_idea_txt)
            dm_hits += v_dm
            if v_dm == 1 and out.get("dm_message"):
                dm_samples.append(str(out["dm_message"]))
            if out.get("kill_reason"):
                kills.append(str(out["kill_reason"]))

        dm_rate = dm_hits / k_p
        stop_rate = stops / k_p
        debate_rate = debates / k_p
        h_s = hook_surprisals[idx] if idx < len(hook_surprisals) else None
        cliche_pen = 0.25 if cliche_flags[idx] else 0.0
        if h_s is not None and math.isfinite(h_s):
            surp_score = float(math.exp(-0.5 * ((h_s - 8.5) / 3.5) ** 2))
            stage_a = float(np.clip(0.45 * dm_rate + 0.25 * stop_rate + 0.18 * debate_rate + 0.12 * surp_score - cliche_pen, 0.0, 1.0))
        else:
            # Re-normalize over active persona signals (never award fake 8.5-bit bonus!)
            stage_a = float(np.clip((0.45 * dm_rate + 0.25 * stop_rate + 0.18 * debate_rate) / 0.88 - cliche_pen, 0.0, 1.0))

        scored.append(
            {
                **c,
                "idea_id": cid,
                "hook_surprisal_bits": round(float(h_s), 3) if (h_s is not None and math.isfinite(h_s)) else None,
                "surprisal_computed": h_s is not None and math.isfinite(h_s),
                "cliche_hook_flag": cliche_flags[idx],
                "dm_send_rate_6p": round(dm_rate, 3),
                "scroll_stop_rate_6p": round(stop_rate, 3),
                "debate_spark_rate_6p": round(debate_rate, 3),
                "stage_a_score": round(stage_a, 4),
                "final_score": round(stage_a, 4),
                "dm_samples": dm_samples[:3],
                "top_critiques": kills[:3],
                "duel_win_rate": None,
            }
        )

    scored.sort(key=lambda x: x["stage_a_score"], reverse=True)

    # Stage B: Unbiased position-debiased tournament (full round-robin <=6; exact 4-regular circulant >6!)
    top_k = min(8, len(scored))
    if top_k >= 2:
        duel_pairs: List[Tuple[int, int]] = []
        if top_k <= 6:
            for i in range(top_k):
                for j in range(i + 1, top_k):
                    duel_pairs.extend([(i, j), (j, i)])
        else:
            seen_pairs: set[Tuple[int, int]] = set()
            for i in range(top_k):
                for offset in (1, 2):
                    j = (i + offset) % top_k
                    key = (min(i, j), max(i, j))
                    if i != j and key not in seen_pairs:
                        seen_pairs.add(key)
                        duel_pairs.extend([(key[0], key[1]), (key[1], key[0])])

        duel_prompts = [
            (
                _PAIRWISE_DUEL_SYS,
                (
                    f"NICHE: {niche}\n\n"
                    f"CONCEPT A:\nHook: {scored[a].get('hook_line','')}\nPremise: {scored[a].get('premise','')}\nPayoff: {scored[a].get('payoff','')}\n\n"
                    f"CONCEPT B:\nHook: {scored[b].get('hook_line','')}\nPremise: {scored[b].get('premise','')}\nPayoff: {scored[b].get('payoff','')}"
                ),
            )
            for a, b in duel_pairs
        ]
        duel_outs = llm_backend.generate_json_batch(duel_prompts, max_new_tokens=60, temperature=0.3)
        wins = np.zeros(top_k, dtype=np.float64)
        played = np.zeros(top_k, dtype=np.float64)
        for (a, b), res in zip(duel_pairs, duel_outs):
            w = str(res.get("winner", "")).strip().upper()
            played[a] += 1.0
            played[b] += 1.0
            m_win = re.search(r"\b(?:CONCEPT\s*)?([AB])\b", w)
            if m_win and not ("A" in w and "B" in w and "OR" in w):
                wins[a if m_win.group(1) == "A" else b] += 1.0
            else:
                wins[a] += 0.5
                wins[b] += 0.5
        for i in range(top_k):
            wr = float(wins[i] / max(1.0, played[i]))
            scored[i]["duel_win_rate"] = round(wr, 3)
            scored[i]["final_score"] = round(0.50 * scored[i]["stage_a_score"] + 0.50 * wr, 4)
        for item in scored[top_k:]:
            item["final_score"] = round(0.50 * item["stage_a_score"], 4)

    scored.sort(key=lambda x: x["final_score"], reverse=True)
    n_green = max(1, int(math.ceil(len(scored) * greenlight_frac)))
    n_rewrite = max(n_green, int(math.ceil(len(scored) * (greenlight_frac + 0.10))))
    for rank, item in enumerate(scored):
        item["rank"] = rank + 1
        fs = float(item["final_score"])
        if rank < n_green and fs >= 0.42:
            item["verdict"] = "GREENLIGHT_SHOOT"
        elif rank < n_rewrite and fs >= 0.25:
            item["verdict"] = "REWRITE_HOOK"
        else:
            item["verdict"] = "KILLED"
    return scored


# --- P2 10x Upgrade: Surgical 0-3s Hook Rewriter (Goldilocks Shannon Surprisal Verified) ---

_HOOK_REWRITE_SYS = """You are an elite viral short-form script doctor.
Rewrite ONLY the 0-3 second opening hook of the user's video into 3 sharply distinct, filmable variants targeting the exact diagnosed weaknesses while connecting honestly to the video's real payoff.

STRICT RULES:
1. Write in the EXACT SAME language/register as the original transcript (English, Hinglish, Hindi, Spanish, etc.).
2. Each spoken_hook_0_3s MUST be 5 to 13 words (natural spoken rhythm, speakable in <=3.0 seconds).
3. ZERO cliché openers ("stop scrolling", "did you know", "here are X tips", "in today's video", "kya aapko pata hai", etc.).
4. Keep prose vivid and concrete (specific numbers, stakes, contradictions) — NEVER word-salad jargon.
5. Produce EXACTLY these 3 archetypes:
   - "contrarian_pattern_break": Attacks a sacred niche assumption or exposes a costly mistake in the first 5 words.
   - "high_stakes_open_loop": Opens an urgent, unresolved curiosity gap (money/status/irreversible error) WITHOUT spoiling the ending.
   - "visual_verbal_dissonance": Pairs a concrete Frame-0 visual action/prop + <=4-word safe-zone text that deliberately contrasts or escalates the spoken line.

Return STRICT JSON ONLY:
{
  "rewrites": [
    {
      "archetype": "contrarian_pattern_break",
      "spoken_hook_0_3s": "<5-13 word spoken line>",
      "frame0_visual_direction": "<=12 word concrete visual action/prop on Frame 0",
      "on_screen_text_3w": "<2-4 word punchy safe-zone overlay or null>",
      "targets_weak_signals": ["<feature_name>"],
      "why_it_beats_original": "<=14 word psychological mechanism"
    }
  ]
}"""

_REQUIRED_REWRITE_ARCHETYPES = (
    "contrarian_pattern_break",
    "high_stakes_open_loop",
    "visual_verbal_dissonance",
)


def _score_hook_text_bits(hook_text: str, model: Any, tokenizer: Any) -> Optional[float]:
    if model is None or tokenizer is None or not hook_text.strip():
        return None
    raw_words = [w for w in hook_text.strip().split() if w]
    if not raw_words:
        return None
    fake_words = [{"word": w, "start": i * 0.20, "end": (i + 1) * 0.20} for i, w in enumerate(raw_words)]
    res = compute_word_surprisal(fake_words, max(3.0, len(fake_words) * 0.20), model, tokenizer)
    vals = [w["surprisal_bits"] for w in res["words"]]
    return float(np.mean(vals)) if vals else None


def _goldilocks_surprisal_fitness(bits: float) -> float:
    return float(math.exp(-0.5 * ((bits - 9.2) / 3.0) ** 2))


def generate_surgical_hook_rewrites(
    whisper_words: List[Dict[str, Any]],
    diagnosis: Dict[str, Any],
    timestamped_fixes: List[Dict[str, Any]],
    niche: str,
    llm_backend: LLMBackend,
    base_model: Any = None,
    base_tokenizer: Any = None,
    scorer_label: str = "base_lm",
    max_attempts: int = 2,
) -> Dict[str, Any]:
    """Generates 3 targeted 0-3s hook rewrites on already-loaded Qwen3-8B and verifies each
    against exact Shannon surprisal (Goldilocks band) + anti-cliché + speakability gates."""
    if not whisper_words or len(whisper_words) < 2:
        return {
            "skipped_reason": "no_speech_transcript",
            "original_hook_0_3s": "",
            "original_hook_bits": None,
            "surprisal_scorer": "unverified",
            "rewrites": [],
            "rejected_count": 0,
        }

    orig_hook_words = [
        str(w["word"]).strip()
        for w in whisper_words
        if float(w["start"]) <= 3.5 and str(w.get("word", "")).strip()
    ]
    if not orig_hook_words:
        orig_hook_words = [str(w["word"]).strip() for w in whisper_words[:10] if str(w.get("word", "")).strip()]
    orig_hook = " ".join(orig_hook_words)
    body_head = " ".join(str(w["word"]).strip() for w in whisper_words[:28])
    body_tail = " ".join(str(w["word"]).strip() for w in whisper_words[-28:])

    weak_edits = (diagnosis.get("top_3_surgical_edits") or [])[:3]
    strengths = (diagnosis.get("top_3_strengths") or [])[:2]
    weak_summary = "\n".join(
        f"- {e.get('feature')}: draft={e.get('draft_value')} vs target={e.get('outlier_median_target')} | {e.get('surgical_edit')}"
        for e in weak_edits
    ) or "- Raise 0-3s hook surprisal, curiosity stakes, and visual-verbal tension."
    strength_summary = "\n".join(
        f"- PROTECT {s.get('feature')} (surplus=+{s.get('log_odds_surplus_phi')})"
        for s in strengths
    )
    fix_summary = "\n".join(
        f"- @{f.get('t_sec')}s [{f.get('category')}]: {f.get('command')}"
        for f in (timestamped_fixes or [])[:3]
    )

    has_scorer = base_model is not None and base_tokenizer is not None
    orig_bits = _score_hook_text_bits(orig_hook, base_model, base_tokenizer) if has_scorer else None
    orig_fit = _goldilocks_surprisal_fitness(orig_bits) if orig_bits is not None else 0.0

    def _validate(item: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
        arch = str(item.get("archetype", "")).strip()
        script = str(item.get("spoken_hook_0_3s", "")).strip().strip('"').strip("'")
        n_units, is_cjk = _count_dm_units(script)
        ok_len = (8 <= n_units <= 28) if is_cjk else (5 <= n_units <= 14)
        is_cliche = bool(_CLICHE_HOOK_RE.search(script))
        rew_bits = _score_hook_text_bits(script, base_model, base_tokenizer) if (has_scorer and script) else None
        delta_bits = (rew_bits - orig_bits) if (rew_bits is not None and orig_bits is not None) else None

        reason = "ok"
        passed = True
        if not script or not ok_len:
            passed, reason = False, f"length_{n_units}_outside_0_3s_budget"
        elif is_cliche:
            passed, reason = False, "cliche_hook_detected"
        elif rew_bits is not None and orig_bits is not None:
            if rew_bits > 14.5:
                passed, reason = False, f"gibberish_risk_{rew_bits:.1f}_bits"
            elif orig_bits < 9.5:
                if rew_bits < orig_bits + 0.35:
                    passed, reason = False, f"surprisal_{rew_bits:.2f}_did_not_beat_{orig_bits:.2f}"
            else:
                if rew_bits < max(7.0, orig_bits - 1.0) or _goldilocks_surprisal_fitness(rew_bits) < orig_fit:
                    passed, reason = False, f"goldilocks_drop_{rew_bits:.2f}_vs_{orig_bits:.2f}"

        record = {
            "archetype": arch,
            "spoken_hook_0_3s": script,
            "frame0_visual_direction": str(item.get("frame0_visual_direction", ""))[:140],
            "on_screen_text_3w": item.get("on_screen_text_3w"),
            "targets_weak_signals": list(item.get("targets_weak_signals") or [])[:3],
            "why_it_beats_original": str(item.get("why_it_beats_original", ""))[:160],
            "original_hook_bits": round(orig_bits, 3) if orig_bits is not None else None,
            "rewrite_hook_bits": round(rew_bits, 3) if rew_bits is not None else None,
            "delta_surprisal_bits": round(delta_bits, 3) if delta_bits is not None else None,
            "verified_beat_original": bool(passed and (delta_bits is None or delta_bits > 0 or (orig_bits or 0.0) >= 9.5)),
            "verification_note": reason,
        }
        return passed, reason, record

    accepted: Dict[str, Dict[str, Any]] = {}
    feedback_lines: List[str] = []

    for _attempt in range(max(1, max_attempts)):
        missing_archs = [a for a in _REQUIRED_REWRITE_ARCHETYPES if a not in accepted]
        if not missing_archs:
            break
        retry_note = (
            "\nPREVIOUS ATTEMPT FEEDBACK (FIX THESE EXACT ISSUES):\n"
            + "\n".join(feedback_lines)
            + f"\nReturn ONLY these missing archetypes: {missing_archs}."
            if feedback_lines
            else ""
        )
        usr_prompt = (
            f"NICHE: {niche}\n"
            f"ORIGINAL 0-3s HOOK: {orig_hook}\n"
            + (f"ORIGINAL HOOK SURPRISAL: {orig_bits:.2f} bits/word (target sweet spot: 7.5-12.5 bits/word)\n" if orig_bits is not None else "")
            + f"TRANSCRIPT OPENING: {body_head}\n"
            f"TRANSCRIPT PAYOFF/ENDING: {body_tail}\n"
            f"WEAKEST SIGNALS TO FIX:\n{weak_summary}\n"
            + (f"WINNING DRIVERS TO PRESERVE:\n{strength_summary}\n" if strength_summary else "")
            + (f"TIMESTAMPED FIXES:\n{fix_summary}\n" if fix_summary else "")
            + retry_note
            + "\nOutput strict JSON only."
        )
        raw = llm_backend.generate_json_batch([(_HOOK_REWRITE_SYS, usr_prompt)], max_new_tokens=420, temperature=0.72)[0]
        feedback_lines = []
        for cand in (raw.get("rewrites") or []):
            if not isinstance(cand, dict):
                continue
            arch = str(cand.get("archetype", "")).strip()
            if arch not in _REQUIRED_REWRITE_ARCHETYPES or arch in accepted:
                continue
            passed, reason, rec = _validate(cand)
            if passed:
                accepted[arch] = rec
            else:
                feedback_lines.append(f"- {arch}: REJECTED ({reason}). Make it sharper, 6-12 concrete words, zero clichés.")

    ordered = [accepted[a] for a in _REQUIRED_REWRITE_ARCHETYPES if a in accepted]
    ordered.sort(key=lambda r: (r["delta_surprisal_bits"] if r["delta_surprisal_bits"] is not None else 0.0), reverse=True)
    return {
        "original_hook_0_3s": orig_hook,
        "original_hook_bits": round(orig_bits, 3) if orig_bits is not None else None,
        "surprisal_scorer": scorer_label if has_scorer else "unverified",
        "rewrites": ordered,
        "rejected_count": len(_REQUIRED_REWRITE_ARCHETYPES) - len(ordered),
    }
