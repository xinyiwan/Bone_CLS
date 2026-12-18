"""
Zero-shot bone-tumour feature classification with MedGemma 1.5 (pilot).

ONE IMAGE PER INFERENCE. The preprocessing pipeline outputs one row per
image/plane (no mixing of orientations). We run the model once per image and
output per-image results to inference_results.csv. Then aggregate across images
for the same (case, feature) by majority vote -> results_sanity.csv.

This deliberately avoids MedGemma's multi-image path: per Google's model card,
MedGemma's multimodal eval is primarily single-image; multi-image comprehension
is NOT formally evaluated. Single-image + aggregate is the trustworthy first
pass. (A true multi-image variant would go in run_single -- see the MULTI-IMAGE
flag -- but sanity-check on known-easy cases first.)

The model weights are loaded in-process with transformers (needs torch); there
is no server/API backend. `--backend vllm` swaps the same in-process load for
vLLM (continuous batching) without changing anything else -- both backends
implement the one-line Generate contract (list of message lists -> list of texts).

THROUGHPUT: generation is batched (--batch-size) and shardable across GPUs
(--num-shards / --shard-index). A 4B model decoding one sequence at a time is
memory-bandwidth bound and leaves an A100 nearly idle; see run_batch.

Workflow:
    # 1. Infer per-image (one row per image/plane; resume-safe, re-run to continue):
    python run_medgemma.py --mode infer --metadata meta.csv --out inference_results.csv

    # 1b. Same, but batched (many images per GPU call -- see run_batch) and split
    #     over the node's 4 GPUs (see jobs/run_medgemma_multigpu.sh):
    python run_medgemma.py --mode infer --metadata meta.csv --batch-size 16 \
        --num-shards 4 --shard-index $i --out inference_results.csv   # -> ...shard$i.csv

    # 2. Aggregate to per-feature majority-vote (pass every shard file):
    python run_medgemma.py --mode aggregate --inference-results inference_results.csv \
        --out results_sanity.csv

    # 2b. Merge shards but KEEP one row per image (this is what review_server.py
    #     reads -- the aggregate above drops image_path):
    python run_medgemma.py --mode combine --inference-results inference_results.shard*.csv \
        --out inference_results_all.csv
    python review_server.py --results inference_results_all.csv

    # 3. Eval aggregated results:
    python run_medgemma.py --mode eval --results results_sanity.csv

    # Few-shot infer (prepend N held-out labeled example turns per feature; see feature_prompts.yaml):
    python run_medgemma.py --mode infer --metadata meta.csv --num-few-shot 2 --out inference_fewshot.csv

    # Quick ad-hoc test: one prompt + one or more images, no CSV/YAML needed:
    python run_medgemma.py --mode quick --image scan1.jpg --prompt "Describe this image."

PROMPTS: all prompt construction (system/user message split, few-shot) lives in
prompts.py. This file only orchestrates infer/aggregate/eval.

LICENSE: MedGemma is governed by the Health AI Developer Foundations (HAI-DEF)
terms of use -- you are responsible for compliance. This script only loads the
public HF weights.

Deps: torch, transformers, pandas, pillow, pyyaml.
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import time
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd
import yaml
from PIL import Image

import prompts  # prompt construction (see prompts.py)

log = logging.getLogger("medgemma")

# `image_path` is the metadata crop path -- the resume/dedup key (see _done_keys)
# and so NOT necessarily what the model saw. `fed_image_path` is the image
# actually loaded and sent (the `_overlay` sibling under --use-contour), and
# `has_contour` records whether that swap really happened for this row (it can
# fall back to the plain crop when no overlay exists). `model_id`,
# `num_few_shot` and `use_contour` stamp the run config onto every row so a
# results CSV is self-describing.
INFERENCE_FIELDS = [
    "case_id", "feature_name", "plane", "modality", "image_path",
    "fed_image_path", "has_contour", "model_id", "num_few_shot", "use_contour",
    "input_text", "raw_output", "thinking", "parsed_label", "reason",
    # Full ranking from --output-mode ranked, e.g. "irregular > lobulated > Round/Oval".
    # parsed_label holds only its head; the tail is what lets a near-miss be told
    # from a wild miss (mean reciprocal rank), so it must not be thrown away.
    "ranking",
    # Stack arm only. `image_path` stays a single real file (the MIDDLE slice) so
    # it remains a valid resume key and something review_server can display;
    # `stack_paths` is the full ordered run that was actually sent.
    "stack_paths", "stack_size",
    # --observe-first only: the model's open description of the image, which the
    # feature answer (parsed_label/reason) was made from. Blank otherwise.
    "observation",
    "ground_truth_label", "correct",
]

# Run config (model_id / num_few_shot / use_contour) is carried through from the
# per-image rows so the aggregate is self-describing too -- otherwise a
# results_sanity.csv can't say which model or prompt setup produced it.
RESULT_FIELDS = [
    "case_id", "feature_name", "num_images_used",
    "per_image_labels", "num_images_correct",
    "raw_output", "parsed_label", "ground_truth_label", "correct",
    "model_id", "num_few_shot", "use_contour", "num_images_with_contour",
]

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_feature_config(path: str | Path) -> Dict[str, dict]:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    return cfg["features"]


# ---------------------------------------------------------------------------
# Image loading  (PNG -> JPEG, in memory)
# ---------------------------------------------------------------------------
def to_jpeg_rgb(path: str | Path, quality: int = 95) -> Image.Image:
    """Load an image and return an RGB PIL image that has been re-encoded as
    JPEG. Gemma's docs recommend JPEG over PNG to avoid encoding-related bias;
    we re-encode in memory (no disk writes) so PNG inputs are handled on the fly.
    Images are already 128x128 crops -- the processor handles the final resize to
    the model's expected input size, so we do NOT resize here."""
    img = Image.open(path).convert("RGB")
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---------------------------------------------------------------------------
# Prompt construction lives in prompts.py (per-model strategy + few-shot). This
# module builds MESSAGES (a list of role/content dicts), not a flat string, so
# system/user roles are separated and few-shot examples can be added as prior
# turns. See prompts.build_medgemma_messages / prompts.build_context.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def load_model(model_id: str):
    """Load MedGemma + processor once, in bf16 (80GB GPU -> no quantization).

    NOTE / VERIFY AGAINST THE CURRENT MODEL CARD (details can shift between
    versions):
      - Class: MedGemma 1.5 is a Gemma-3 image-text-to-text model; we load it
        with AutoModelForImageTextToText. Confirm the card doesn't recommend a
        different class or `pipeline(...)` helper.
      - Chat template: we let the PROCESSOR insert image tokens via
        apply_chat_template (see run_single) rather than hand-writing
        <start_of_image>. Confirm the card's message format matches.
      - 27B: pass model_id=google/medgemma-27b-it for a head-to-head. BUT VERIFY
        on HF whether a "1.5"-tagged 27B with the same multi-slice CT/MRI support
        exists -- the multi-slice feature is 1.5-specific. If only the 1.5 4B has
        it, keep 4B as primary and treat 27B as a secondary comparison run.
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = torch.bfloat16  # bf16: stable, and VRAM is not a constraint here
    # use_fast=True -> the fast (torchvision) image processor; silences the
    # "slow image processor" warning and speeds up preprocessing.
    processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
    # LEFT padding is mandatory for BATCHED generation on a decoder-only model:
    # generation continues from the LAST position, so right-padding would make the
    # model continue from pad tokens and emit garbage for every short prompt in the
    # batch. It also makes every sequence's prompt end at the same index, so
    # run_batch can slice off the generated part with a single input_len.
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        # --- smaller-GPU fallback (uncomment + `pip install bitsandbytes`): ---
        # load_in_4bit=True,
        # bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model.eval()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        alloc = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        log.info("GPU memory after load: %.1f GB allocated, %.1f GB reserved", alloc, reserved)
    return model, processor


def _strip_padding_tokens(text: str, processor) -> str:
    """Remove the STRUCTURAL special tokens from a decoded completion, keeping
    any thinking delimiters.

    Sequences that finish early are padded to the batch's longest, so decoding
    with skip_special_tokens=False leaves a tail of pad tokens (plus bos/eos).
    Those are noise in the CSV. The thought markers must survive, so they are
    excluded by name rather than by "is it special".
    """
    tok = getattr(processor, "tokenizer", processor)
    keep = set(THINK_START_MARKERS) | set(THINK_END_MARKERS)
    drop = {getattr(tok, f"{k}_token", None) for k in ("pad", "bos", "eos", "unk")}
    # Some checkpoints list extra structural tokens (e.g. <start_of_image>) only
    # in additional_special_tokens; those are noise here too.
    drop |= set(getattr(tok, "additional_special_tokens", []) or [])
    for t in sorted((t for t in drop if t and t not in keep), key=len, reverse=True):
        text = text.replace(t, "")
    return text


def run_batch(model, processor, batch: List[List[dict]], max_new_tokens: int = 1024,
             repetition_penalty: float = 1.3, no_repeat_ngram_size: int = 4,
             temperature: float = 0.0, top_p: float = 0.95) -> List[str]:
    """A LIST of chat message lists -> one raw decoded text each (greedy).

    Each `messages` is the backend-neutral format built in prompts.py: a list of
    {"role", "content"} where content items are {"type": "text", ...} or
    {"type": "image", "image": <PIL>}. The processor's chat template inserts the
    image placeholders the way THIS model expects -- do not hand-insert
    <start_of_image>. Few-shot example turns and multi-image prompts are just
    additional messages / image content items; nothing here needs to change.

    WHY BATCH: decoding a 4B model at batch size 1 is memory-bandwidth bound --
    every generated token streams all the weights from HBM to serve a single
    sequence, leaving the GPU's compute units almost idle. Batching streams the
    weights once per step for N sequences, so throughput scales nearly linearly
    until the batch becomes compute-bound. Prompts are padded LEFT (see
    load_model), so the prompt of every sequence ends at the same index and
    `out[:, input_len:]` is exactly the generated continuation for each row.

    Caveat inherent to static batching: the call returns only when the SLOWEST
    member of the batch stops, so one long thinking block holds up its whole
    batch. infer() mitigates this by grouping same-feature rows together; the
    vLLM backend removes it entirely via continuous batching.

    repetition_penalty/no_repeat_ngram_size guard against degenerate looping
    ("The lesion is centered in the proximal femur." x200 until max_new_tokens
    cuts it off) -- observed on the STACK arm, where dozens of images push the
    prompt far longer than the single-slice runs this greedy config was never
    stress-tested against. no_repeat_ngram_size=4 hard-forbids repeating any
    4-token run verbatim, which is what a real answer never needs to do, so it
    should not touch legitimate output; repetition_penalty softly discourages
    reusing any already-generated token. Both are no-ops on short answers, so
    the label arm's JSON output is unaffected. If a genuinely repetitive but
    CORRECT phrase gets mangled, lower repetition_penalty before disabling
    no_repeat_ngram_size -- the ngram block is the one actually preventing the
    loop; the penalty just makes it less likely to start.
    """
    import torch

    inputs = processor.apply_chat_template(
        batch,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    ).to(model.device, dtype=model.dtype)  # .to(dtype) casts only float tensors (pixel_values); input_ids stay long

    input_len = inputs["input_ids"].shape[-1]
    # temperature 0 = greedy (the default, deterministic). > 0 = sampling: each run can
    # give a different answer, which is what the repeat runs measure.
    sampling = ({"do_sample": False} if temperature <= 0
                else {"do_sample": True, "temperature": temperature, "top_p": top_p})
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             repetition_penalty=repetition_penalty,
                             no_repeat_ngram_size=no_repeat_ngram_size, **sampling)
    # Decoded with skip_special_tokens=FALSE on purpose. The thinking block is
    # delimited by special tokens (<unused94>/<unused95>); skipping them deletes
    # the delimiters while leaving the thought text glued to the answer, so
    # extract_thinking() finds no start marker and silently returns "" -- an
    # empty `thinking` column that looks like "the model didn't think" and is
    # indistinguishable from it. _strip_padding_tokens() then removes the
    # structural tokens (pad/bos/eos) that skipping used to take care of, while
    # keeping the thought delimiters the parser needs.
    texts = processor.batch_decode(out[:, input_len:], skip_special_tokens=False)
    return [_strip_padding_tokens(t, processor).strip() for t in texts]


# A backend is just a callable: (list of message lists) -> list of raw texts.
# Batch-shaped even for a single item, so the HF and vLLM backends are drop-in
# swappable (vLLM only pays off when it is handed many prompts at once).
Generate = Callable[[List[List[dict]]], List[str]]


def make_hf_generate(model_id: str, max_new_tokens: int, repetition_penalty: float = 1.3,
                     no_repeat_ngram_size: int = 4, temperature: float = 0.0,
                     top_p: float = 0.95) -> Generate:
    """In-process HuggingFace backend (loads weights locally; needs torch).

    Retries on CUDA OOM by splitting the batch in half, so an over-large
    --batch-size degrades to slower-but-working instead of killing the run.
    """
    import torch

    model, processor = load_model(model_id)

    def generate(batch: List[List[dict]]) -> List[str]:
        try:
            return run_batch(model, processor, batch, max_new_tokens,
                             repetition_penalty=repetition_penalty,
                             no_repeat_ngram_size=no_repeat_ngram_size,
                             temperature=temperature, top_p=top_p)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            torch.cuda.empty_cache()
            mid = len(batch) // 2
            log.warning("CUDA OOM at batch size %d -- retrying as %d + %d "
                        "(lower --batch-size to avoid this)", len(batch), mid, len(batch) - mid)
            return generate(batch[:mid]) + generate(batch[mid:])

    return generate


def make_vllm_generate(
    model_id: str,
    max_new_tokens: int,
    max_images_per_prompt: int = 1,
    gpu_memory_utilization: float = 0.90,
    max_model_len: Optional[int] = None,
    repetition_penalty: float = 1.3,
) -> Generate:
    """vLLM backend: same (messages -> text) contract, much higher throughput.

    vLLM does CONTINUOUS batching -- a finished sequence is immediately replaced
    by a queued one instead of the whole batch waiting on its slowest member --
    plus a paged KV cache and CUDA graphs. Feed it large batches (--batch-size
    256+); the scheduler decides the real per-step batch itself.

    We build the prompt STRING with the HF processor's chat template (tokenize=
    False) and hand the PIL images to vLLM separately via multi_modal_data. That
    is the documented offline multimodal path and it keeps the exact same prompt
    text as the HF backend, so results are comparable between the two.

    VERIFY against the installed vLLM: multimodal Gemma-3 support, and that
    `limit_mm_per_prompt` covers your few-shot image count (1 query image + N
    few-shot images) -- prompts exceeding it are rejected.
    """
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        limit_mm_per_prompt={"image": max_images_per_prompt},
        gpu_memory_utilization=gpu_memory_utilization,
        **({"max_model_len": max_model_len} if max_model_len else {}),
    )
    # do_sample=False in the HF path == greedy == temperature 0 here.
    # repetition_penalty mirrors the HF path's degenerate-loop guard (see
    # run_batch); vLLM's SamplingParams has no no_repeat_ngram_size equivalent,
    # so this is the only lever available on this backend.
    sampling = SamplingParams(temperature=0.0, max_tokens=max_new_tokens,
                              repetition_penalty=repetition_penalty)

    def generate(batch: List[List[dict]]) -> List[str]:
        requests = []
        for messages in batch:
            text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            images = [c["image"] for m in messages
                      for c in m.get("content", []) if c.get("type") == "image"]
            req = {"prompt": text}
            if images:
                req["multi_modal_data"] = {"image": images}
            requests.append(req)
        outs = llm.generate(requests, sampling)
        return [o.outputs[0].text.strip() for o in outs]

    return generate


def make_generate(backend: str, model_id: str, max_new_tokens: int, num_few_shot: int = 0,
                  repetition_penalty: float = 1.3, no_repeat_ngram_size: int = 4,
                  max_images_per_prompt: int = 1, temperature: float = 0.0,
                  top_p: float = 0.95) -> Generate:
    """Build the backend named by --backend. Both honour the same Generate contract.

    max_images_per_prompt must cover the largest turn this run will ever send --
    for --input-mode stack that is max_slices (up to 85), not num_few_shot + 1.
    vLLM rejects any prompt over its `limit_mm_per_prompt`, so under-setting this
    silently drops or errors on the largest stacks rather than degrading gracefully.
    """
    if backend == "vllm":
        if temperature > 0:
            raise SystemExit("--temperature > 0 (sampling) is implemented for --backend hf only")
        return make_vllm_generate(model_id, max_new_tokens,
                                  max_images_per_prompt=max(1, num_few_shot + 1, max_images_per_prompt),
                                  repetition_penalty=repetition_penalty)
    return make_hf_generate(model_id, max_new_tokens, repetition_penalty=repetition_penalty,
                            no_repeat_ngram_size=no_repeat_ngram_size,
                            temperature=temperature, top_p=top_p)


# ---------------------------------------------------------------------------
# Parsing + aggregation
# ---------------------------------------------------------------------------
# MedGemma/Gemma-3 "thinking" mode wraps a chain-of-thought in <unused94>thought
# ... <unused95> BEFORE the final answer. The thought itself echoes the label
# options and draft JSON, so we MUST parse only the answer that follows the last
# end-of-thought marker -- otherwise the label list inside the thought poisons
# both JSON extraction and any word-scan fallback.
THINK_START_MARKERS = ("<unused94>", "<start_of_thought>")
THINK_END_MARKERS = ("<unused95>", "</thought>", "<end_of_turn>")


def was_truncated(raw: str) -> bool:
    """True when the model opened a thinking block and never closed it.

    That means generation hit --max-new-tokens mid-thought, so the final answer
    was never emitted and there is nothing to parse. Worth detecting explicitly
    rather than letting the parser guess: see the note in _answer_region for the
    systematic error that guessing produced."""
    if not any(m in raw for m in THINK_START_MARKERS):
        return False
    return not any(m in raw for m in THINK_END_MARKERS if m != "<end_of_turn>")


def _answer_region(raw: str) -> str:
    """Everything after the last end-of-thought marker (the final answer), or the
    whole string when the model didn't emit a thinking block.

    A thought that STARTED but never ENDED is truncation, not an answer. Returning
    the raw string in that case (which is what falling through this loop does) is
    not a harmless fallback -- it hands the entire chain-of-thought to the word
    scan in parse_answer, and every thought enumerates all the option words while
    reasoning about them. That scan returns the first match in `options` order, so
    EVERY truncated generation resolved to the first option, `round_oval`,
    including ones whose last line was "the outline is not round_oval". The result
    was a large, silent, one-directional inflation of that class."""
    if was_truncated(raw):
        return ""
    s = raw
    for marker in THINK_END_MARKERS:
        # <end_of_turn> TERMINATES the answer; it does not precede it. Splitting
        # on it and keeping the tail returned "" for every reply that ended with
        # it -- i.e. all of them -- which is why the free-text `reason` column
        # came back empty. Thought-end markers still split; this one truncates.
        if marker == "<end_of_turn>":
            continue
        if marker in s:
            s = s.rsplit(marker, 1)[-1]
    return s.split("<end_of_turn>", 1)[0]


def extract_thinking(raw: str) -> str:
    """The model's full chain-of-thought: the text between the think-start and
    think-end markers. "" when the model emitted no thinking block. This is the
    real reasoning -- richer than the one-line `reason` in the final answer JSON."""
    start = -1
    for m in THINK_START_MARKERS:
        i = raw.find(m)
        if i != -1:
            start = i + len(m)
            break
    if start == -1:
        return ""
    rest = raw[start:].lstrip()
    if rest[:7].lower() == "thought":            # drop the leading "thought" token
        rest = rest[7:].lstrip()
    for m in THINK_END_MARKERS:
        j = rest.find(m)
        if j != -1:
            rest = rest[:j]
            break
    return rest.strip()


def _extract_json(raw: str) -> Optional[dict]:
    """The final JSON object in the answer region, tolerant of ```json fences and
    of the thinking block. Prefers the LAST {...} that parses (the real answer,
    not a draft inside the thought)."""
    import json
    import re

    s = _answer_region(raw).replace("```json", "```")
    if "```" in s:                        # prefer the last fenced chunk with a brace
        for chunk in reversed([c for c in s.split("```") if "{" in c]):
            s = chunk
            break
    s = s.strip()
    try:                                  # clean case: the region is just the JSON
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:  # noqa: BLE001
        pass
    for cand in reversed(re.findall(r"\{[^{}]*\}", s, re.DOTALL)):  # last flat {...}
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:  # noqa: BLE001
            continue
    return None


def parse_answer(raw: str, options: List[str]) -> tuple[str, str]:
    """Parse the model's structured answer into (prediction, reason).

    Reads ONLY the answer region (after the thinking block), most-reliable method
    first:
      1. a well-formed JSON object -> take prediction/reason;
      2. else pull the "prediction"/"reason" keys directly with regex (salvages a
         truncated or loosely-formatted final JSON -- prediction comes first, so
         it survives even when the reason is cut off);
      3. only as a last resort, scan the answer region for a standalone option
         word (never the thought, so the printed options list can't poison it).
    `prediction` is matched case-insensitively to `options` (canonical casing
    returned); 'PARSE_FAILED' when nothing matches. `reason` is "" when absent.
    """
    import re

    lowered = {o.lower(): o for o in options}
    region = _answer_region(raw)
    reason = ""

    # 1. Well-formed JSON.
    obj = _extract_json(raw)
    if obj is not None:
        reason = str(obj.get("reason", "")).strip()
        pred = str(obj.get("prediction", "")).strip().lower()
        if pred in lowered:
            return lowered[pred], reason

    # 2. Loose/truncated JSON: pull the keys straight from the answer region.
    mr = re.search(r'"reason"\s*:\s*"([^"]*)"', region, re.DOTALL)
    if mr and not reason:
        reason = mr.group(1).strip()
    mp = re.search(r'"prediction"\s*:\s*"([^"]*)"', region)
    if mp and mp.group(1).strip().lower() in lowered:
        return lowered[mp.group(1).strip().lower()], reason

    # 3. Last resort: a standalone option word in the answer region.
    #
    # Must be UNAMBIGUOUS. Returning the first match in `options` order silently
    # turns "is it A or B?" into "A", and because the option list is in a fixed
    # canonical order that bias always points at the same class. An answer region
    # naming several options is not a weak answer, it is not an answer at all.
    words = set(region.lower().replace(".", " ").replace(",", " ").replace('"', " ").split())
    hits = [o for o_low, o in lowered.items() if o_low in words]
    if len(hits) == 1:
        return hits[0], reason
    return "PARSE_FAILED", reason


def is_degenerate(raw: str, min_repeats: int = 6) -> bool:
    """True when the reply looks like a greedy repetition loop rather than a
    template deviation: the same sentence-ish chunk repeated min_repeats+ times
    back to back. Distinguishing this from a merely malformed reply (e.g. a
    "FINDINGS:" heading instead of the four asked for) matters because the fix
    is different -- a repetition loop is a decoding problem (see run_batch's
    repetition_penalty/no_repeat_ngram_size), while a wrong heading is a prompt
    problem that turning up those knobs will not touch.
    """
    import re
    region = _answer_region(raw)
    for sentence in re.findall(r"[^.!?]{15,}[.!?]", region):
        if region.count(sentence) >= min_repeats:
            return True
    return False


# Heading match for the ranked/prose arms. Deliberately misspelling-tolerant:
# the model very often writes "ASSESMENT" (and "ASESSMENT"/"ASSESSEMENT"), and an
# exact match threw away otherwise perfect answers over one letter. Anchored to
# the start of a line and followed by ':' or end-of-line, so the word appearing
# mid-sentence in the prose ("...my assessment is...") is not mistaken for the
# heading. Spelling of the ANSWER still matters; spelling of the LABEL is what we
# actually score, and that is matched exactly against label_options.
ASSESSMENT_HEADING = re.compile(r"(?im)^[#*\s>-]*A+S+E+S+E?M+E+N+T'?S?[:*\s]*")


def parse_ranking(raw: str, options: List[str]) -> tuple[str, str]:
    """Parse the ranked arm's ASSESSMENT line -> (top_label, "a > b > c").

    Returns ("PARSE_FAILED", ranking) when the line is missing or does not name
    every option exactly once. That strictness is deliberate: a partial ranking
    cannot be scored (is a missing label ranked last, or overlooked?), and
    silently keeping the first token would turn a malformed answer into a
    confident one.

    Tolerant of the heading variants the model actually emits -- '# ASSESSMENT:',
    '**ASSESSMENT:**', '## ASSESSMENT', the frequent misspelling 'ASSESMENT'
    (see ASSESSMENT_HEADING) -- and of it echoing the prompt's own format lines
    earlier in the reply, by taking the LAST ASSESSMENT block. When no heading
    survives at all, the last line that is itself a complete ranking is used.

    Ties are accepted: the model writes '=' (or '>=' / '~') between labels it
    won't separate, e.g. "irregular > Round/Oval = lobulated". The tie is kept
    verbatim in `ranking` -- collapsing it to a strict order would invent a
    preference the model declined to state. A tie ACROSS THE TOP ("a = b > c")
    has no single top label, so it is a parse failure for `parsed_label` even
    though the ranking itself is returned for review.
    """
    region = _answer_region(raw)
    candidates: List[str] = []
    blocks = ASSESSMENT_HEADING.split(region)
    if len(blocks) >= 2:
        # The last block is the real answer; earlier ones are echoed instructions.
        candidates.append(next((l for l in blocks[-1].splitlines() if l.strip()), ""))
    # Then any line that IS a ranking, last one first -- covers a heading dropped
    # or mangled beyond the pattern, and a heading followed by prose with the
    # ranking further down. _rank_line only accepts a line naming every option
    # exactly once, so prose cannot match by accident.
    candidates += list(reversed(region.splitlines()))

    for line in candidates:
        top, ranking = _rank_line(line, options)
        if ranking:
            return top, ranking
    return "PARSE_FAILED", ""


def _rank_line(line: str, options: List[str]) -> tuple[str, str]:
    """One candidate ASSESSMENT line -> (top_label, normalized ranking).

    Returns ("PARSE_FAILED", "") unless the line names every option exactly once,
    and ("PARSE_FAILED", ranking) when it does but ties across the top."""
    line = line.replace("*", "").strip().lstrip(":").strip()

    # Split on the separators while keeping them, so the tie structure survives
    # into `ranking`. Longest alternatives first so '>=' doesn't match as '>'.
    parts = re.split(r"\s*(>=|=>|≥|>>|~=|>|=|~)\s*", line)
    labels, seps = parts[0::2], parts[1::2]

    by_lower = {o.lower(): o for o in options}
    ranked = [by_lower.get(p.strip().strip(".").lower()) for p in labels]
    if len(ranked) != len(options) or any(r is None for r in ranked) or len(set(ranked)) != len(options):
        return "PARSE_FAILED", ""

    # Normalize each separator to '>' (strict) or '=' (tie).
    norm = ["=" if s in ("=", "~", "~=") else ">" for s in seps]
    ranking = ranked[0]
    for s, lab in zip(norm, ranked[1:]):
        ranking += f" {s} {lab}"
    if norm and norm[0] == "=":     # no single best label
        return "PARSE_FAILED", ranking
    return ranked[0], ranking  # type: ignore[return-value]


def has_gt(gt: str) -> bool:
    """A ground-truth label worth scoring: not blank and not the "unknown" marker
    the preprocess step writes for subjects without an assessment label."""
    return str(gt).strip().lower() not in {"", "unknown"}


def aggregate(labels: List[str]) -> str:
    """Majority vote over per-image labels, ignoring PARSE_FAILED. Deterministic
    tie-break: earliest-occurring among the tied labels. All-failed -> PARSE_FAILED."""
    valid = [l for l in labels if l != "PARSE_FAILED"]
    if not valid:
        return "PARSE_FAILED"
    counts = Counter(valid)
    top = max(counts.values())
    tied = {l for l, n in counts.items() if n == top}
    for l in valid:                       # first occurrence wins ties
        if l in tied:
            return l
    return valid[0]


# ---------------------------------------------------------------------------
# Inference loop (resume-safe)
# ---------------------------------------------------------------------------
def _done_keys(out_path: Path) -> set:
    """Already-inferred images, so re-running resumes instead of duplicating.
    Keyed per image: (case_id, feature_name, image_path)."""
    if not out_path.exists():
        return set()
    df = pd.read_csv(out_path, dtype=str).fillna("")
    if df.empty or "image_path" not in df.columns:
        return set()
    return set(zip(df["case_id"], df["feature_name"], df["image_path"]))


def _check_resumable(out_path: Path) -> None:
    """Fail loudly when --out exists but was written with a different column set.

    We append with a fixed DictWriter fieldname list, so appending to a CSV whose
    header doesn't match would silently write values under the wrong headings.
    Older runs (before fed_image_path / model_id / ... were added) hit this."""
    if not out_path.exists() or out_path.stat().st_size == 0:
        return
    with open(out_path, newline="") as fh:
        header = next(csv.reader(fh), [])
    if header != INFERENCE_FIELDS:
        missing = [c for c in INFERENCE_FIELDS if c not in header]
        raise SystemExit(
            f"{out_path} was written with a different schema, so this run cannot append to it.\n"
            f"  missing column(s): {missing or 'none'}\n"
            f"  extra column(s):   {[c for c in header if c not in INFERENCE_FIELDS] or 'none'}\n"
            "Pass a fresh --out path (the old CSV stays valid for aggregate/review)."
        )


def _overlay_variant(path: Path) -> Optional[Path]:
    """The `_overlay` (red-contour) sibling produced by the preprocessing pipeline,
    or None if it doesn't exist. Naming shared with prompts.overlay_variant."""
    ov = prompts.overlay_variant(path)
    return ov if ov.exists() else None


def subject_of_image(path_str: str) -> str:
    """Subject id from a crop path. Preprocess writes crops as
    out_root/<case_id>/<feature>/<file>, and case_id is '<subject>' or, for
    --unit study, '<subject>__<session>' (pipeline._safe_name turns '/' into
    '__'). So the subject is the case_id directory's part before any '__'."""
    return Path(path_str).parent.parent.name.split("__")[0]


def row_location(row: pd.Series, loc_cols: List[str]) -> Optional[str]:
    """Anatomical location for a row, read from metadata columns (the preprocess
    step's --clinical-csv merge writes these in). Blank if none present."""
    parts = [str(row[c]).strip() for c in loc_cols if c in row.index and str(row[c]).strip()]
    return ", ".join(parts) if parts else None


def _plan_stacks(df: pd.DataFrame, features: Dict[str, dict], location_cols: List[str],
                 use_contour: bool, done: set, log) -> List[dict]:
    """One task per ORDERED RUN of slices: (case, feature, modality, plane).

    The metadata is still one row per image -- preprocess writes it that way for
    both modes -- so the run has to be reassembled here. `stack_pos` is what makes
    that safe: sorting on it (not on file order, which is lexicographic and puts
    slice 10 before slice 2) restores anatomical order, and comparing the group
    size against `stack_size` catches a run whose middle is missing, which would
    otherwise be fed to the model as if it were contiguous.

    The resume key stays (case, feature, image_path) with image_path = the MIDDLE
    slice: one real file, unique per run, and the most representative thing for
    the viewer to show.
    """
    if "stack_pos" not in df.columns:
        raise SystemExit("--input-mode stack needs the `stack_pos`/`stack_size` columns written "
                         "by preprocess with slice_mode: stack (see feature_config_stack.yaml); "
                         "this metadata.csv has neither, so it is a top_k run")
    tasks: List[dict] = []
    for (case_id, feature, modality, plane), g in df.groupby(
            ["case_id", "feature_name", "modality", "plane"], sort=False):
        if feature not in features:
            log.warning("no config for feature %r (case %s) -- skipping", feature, case_id)
            continue
        g = g.copy()
        g["stack_pos"] = pd.to_numeric(g["stack_pos"], errors="coerce")
        if g["stack_pos"].isna().any():
            log.warning("%s/%s %s %s: rows without stack_pos -- not a stack, skipping",
                        case_id, feature, modality, plane)
            continue
        g = g.sort_values("stack_pos")

        declared = pd.to_numeric(g["stack_size"], errors="coerce").dropna().unique()
        if len(declared) == 1 and int(declared[0]) != len(g):
            log.warning("%s/%s %s %s: %d slice(s) present but stack_size says %d -- "
                        "incomplete run, skipping", case_id, feature, modality, plane,
                        len(g), int(declared[0]))
            continue

        paths = [Path(p) for p in g["image_path"]]
        mid = str(paths[len(paths) // 2])
        if (case_id, feature, mid) in done:
            continue

        fed, n_contour = [], 0
        for p in paths:
            ov = _overlay_variant(p) if use_contour else None
            fed.append(ov or p)
            n_contour += ov is not None
        if use_contour and n_contour != len(paths):
            log.warning("%s/%s %s %s: only %d/%d slices have an _overlay -- feeding plain crops "
                        "for the rest", case_id, feature, modality, plane, n_contour, len(paths))

        row0 = g.iloc[0]
        tasks.append({
            "case_id": case_id,
            "feature": feature,
            "plane": plane,
            "modality": modality,
            "image_path": mid,
            "fed_paths": fed,
            "has_contour": use_contour and n_contour == len(paths),
            "gt": row0.get("ground_truth_label", ""),
            "context": prompts.build_context(
                modality, plane,
                location=row_location(row0, location_cols),
                has_contour=use_contour and n_contour == len(paths),
                n_slices=len(fed),
            ),
        })
        log.info("%s/%s %s %s: stack of %d slice(s)", case_id, feature, modality, plane, len(fed))
    return tasks


def infer(
    metadata_csv: Path,
    config_path: Path,
    out_path: Path,
    generate: Generate,
    use_contour: bool = False,
    location_cols: Optional[List[str]] = None,
    num_few_shot: int = 0,
    model_id: str = "",
    batch_size: int = 1,
    shard_index: int = 0,
    num_shards: int = 1,
    output_mode: str = "label",
    input_mode: str = "slice",
    observe_first: bool = False,
) -> None:
    """Infer per-image labels from flattened metadata (one row per image/plane).

    observe_first=True: two generate() calls per image. First an open description
    of the image (prompts.build_observe_messages, no feature vocabulary); then the
    feature prompt as a follow-up turn in the same conversation, so the label is
    made after the model has described the lesion. Single-slice, zero-shot only.

    Writes one output row per image; resume-safe (re-running skips images already
    present in out_path). A separate aggregate_results() call majority-votes the
    per-image labels into per-(case, feature) labels.

    batch_size > 1 sends that many images to the model per generate() call (see
    run_batch for why this is the main throughput lever). Rows are stable-sorted
    by feature first so a batch shares one system prompt -- less padding waste,
    and members finish at more similar lengths, which matters because a static
    batch is only as fast as its slowest member.

    shard_index/num_shards split the work across processes (one per GPU) by
    taking every num_shards-th row. Every shard MUST write its own --out file:
    they append concurrently and would otherwise interleave into corrupt CSV
    rows. Pass all the shard CSVs to --mode aggregate afterwards.

    num_few_shot > 0 prepends up to that many labeled example turns (from each
    feature's `examples:` block in the YAML) before the query image. To avoid
    train-on-test leakage, EVERY image of any subject used as an example is held
    out of inference (subject-level, since an example reveals that subject's
    label); the count is logged at startup.

    `model_id` is recorded on every row (with num_few_shot / use_contour) purely
    so the CSV says which run produced it -- generation itself goes through the
    `generate` callable, which already has the model bound.
    """
    # free_text has no vocabulary to demonstrate -- a labeled exemplar would only
    # teach it to answer tersely with a term it was told not to use. ranked DOES
    # have a vocabulary (it orders it), so prompts.build_medgemma_messages builds
    # it a proper ranked-format exemplar instead of refusing it.
    if output_mode == "free_text" and num_few_shot > 0:
        raise SystemExit("--output-mode free_text is zero-shot only (a labeled exemplar answers "
                         "with a bare term, teaching back the forced-choice format this arm "
                         "exists to avoid); drop --num-few-shot")
    if input_mode == "stack" and num_few_shot > 0:
        raise SystemExit("--input-mode stack is zero-shot only: an exemplar would be a whole "
                         "second stack, and resolve_few_shot loads one image per example")
    if observe_first and (num_few_shot > 0 or input_mode == "stack" or output_mode != "label"):
        raise SystemExit("--observe-first supports only zero-shot, single-slice, label mode "
                         "(drop --num-few-shot / --input-mode stack / --output-mode)")
    location_cols = location_cols or ["skeletal_location", "location_within_bone"]
    features = load_feature_config(config_path)
    config_dir = Path(config_path).resolve().parent
    df = pd.read_csv(metadata_csv, dtype=str).fillna("")
    # The UNSHARDED frame: the "other planes of this lesion" prompt context must
    # be derived from all images of a case, not just the ones in this shard, or
    # the prompt would silently depend on how the work was split.
    df_full = df
    n_total = len(df)
    if num_shards > 1:
        # Strided (not contiguous) split: every shard gets a mix of cases, so an
        # uneven number of images per case can't leave one GPU running long after
        # the others have finished.
        df = df.iloc[shard_index::num_shards]
        log.info("shard %d/%d -> %d of %d metadata row(s)",
                 shard_index, num_shards, len(df), n_total)
    _check_resumable(out_path)
    done = _done_keys(out_path)
    log.info("%d image row(s) in metadata; %d already done -> skipping those", len(df), len(done))
    log.info("run config: model=%s | %s | contour=%s", model_id or "(unset)",
             f"{num_few_shot}-shot" if num_few_shot > 0 else "zero-shot",
             "on" if use_contour else "off")

    # Few-shot: load example turns per feature once (cached). A few-shot example
    # reveals the label for its whole subject, so to avoid train-on-test leakage
    # we exclude EVERY image of any example subject from inference (not just the
    # exact example image). Subject is read from the crop path's layout
    # (out_root/<case_id>/<feature>/<file>; case_id may be '<subj>__<session>').
    few_shot_by_feature: Dict[str, List[dict]] = {}
    few_shot_subjects: set = set()
    few_shot_paths: set = set()
    if num_few_shot > 0:
        for feat, fcfg in features.items():
            for p in prompts.few_shot_image_paths(fcfg, config_dir):
                few_shot_paths.add(p)
                few_shot_paths.add(str(Path(p).resolve()))
                few_shot_subjects.add(subject_of_image(p))
            examples = prompts.resolve_few_shot(fcfg, config_dir, to_jpeg_rgb,
                                                limit=num_few_shot, use_contour=use_contour)
            few_shot_by_feature[feat] = examples
            log.info("feature %r: %d few-shot example(s) loaded", feat, len(examples))

        # Report how much of the eval set the leakage guard removes.
        subj_series = df_full["case_id"].str.split("/").str[0]
        n_excluded = int(subj_series.isin(few_shot_subjects).sum())
        log.warning("leakage guard: %d example subject(s) %s -> excluding their %d image(s) "
                    "from inference/eval", len(few_shot_subjects), sorted(few_shot_subjects), n_excluded)

    # --- Pass 1: plan. Resolve every row that still needs inference into a task
    # (all the skip/leakage/contour decisions, and the prompt context), WITHOUT
    # loading images -- so we can order the work before committing memory.
    tasks: List[dict] = []
    for _, row in df.iterrows():
        case_id = row["case_id"]
        feature = row["feature_name"]
        img_path_str = row["image_path"]
        if (case_id, feature, img_path_str) in done:
            continue
        # Leakage guard: skip every image of any subject used as a few-shot
        # example (subject-level, not just the exact example image).
        if case_id.split("/")[0] in few_shot_subjects:
            log.info("skip %s -- subject used as a few-shot example (leakage guard)", img_path_str)
            continue
        if img_path_str in few_shot_paths or str(Path(img_path_str).resolve()) in few_shot_paths:
            log.info("skip %s -- few-shot example image (leakage guard)", img_path_str)
            continue
        if feature not in features:
            log.warning("no config for feature %r (case %s) -- skipping", feature, case_id)
            continue

        plane = row.get("plane", "")
        img_path = Path(img_path_str)

        has_contour = False
        if use_contour:  # feed the radiologist-contour overlay instead of the plain crop
            ov = _overlay_variant(img_path)
            if ov is not None:
                img_path, has_contour = ov, True
            else:
                log.warning("no _overlay for %s -- using plain crop (no contour)", img_path_str)

        tasks.append({
            "case_id": case_id,
            "feature": feature,
            "plane": plane,
            "modality": row.get("modality", ""),
            "image_path": img_path_str,
            "fed_paths": [img_path],
            "has_contour": has_contour,
            "gt": row.get("ground_truth_label", ""),
            "context": prompts.build_context(
                row.get("modality", ""), plane,
                location=row_location(row, location_cols),
                has_contour=has_contour,
            ),
        })

    if input_mode == "stack":
        tasks = _plan_stacks(df, features, location_cols, use_contour, done, log)

    # Group same-feature rows into the same batch: they share the (long) system
    # prompt, so padding waste is minimal and they tend to finish at similar
    # lengths -- which matters because a static batch costs its SLOWEST member.
    # Stable sort, so metadata order is preserved within a feature.
    tasks.sort(key=lambda t: t["feature"])
    n_batches = (len(tasks) + batch_size - 1) // max(batch_size, 1)
    log.info("%d image(s) to infer in %d batch(es) of up to %d", len(tasks), n_batches, batch_size)

    new_file = not out_path.exists()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=INFERENCE_FIELDS)
        if new_file:
            writer.writeheader()
            fh.flush()

        # --- Pass 2: execute, one batch at a time. Images are loaded per batch
        # (not all up front) so peak host memory stays bounded by batch_size.
        t_start = time.perf_counter()
        n_done = 0
        for bi in range(n_batches):
            chunk = tasks[bi * batch_size:(bi + 1) * batch_size]
            batch_messages: List[List[dict]] = []
            batch_tasks: List[dict] = []
            batch_observe: List[List[dict]] = []
            for t in chunk:
                try:
                    images = [to_jpeg_rgb(p) for p in t["fed_paths"]]
                except Exception as e:  # noqa: BLE001 -- missing/unreadable image
                    log.warning("skip %s (%s / %s): %s",
                                t["image_path"], t["case_id"], t["feature"], e)
                    continue
                if observe_first:
                    # Step 1 only here; the feature messages are built after the
                    # observations come back (below), so both steps stay batched.
                    batch_observe.append(prompts.build_observe_messages(images[0], t["context"]))
                    batch_tasks.append(dict(t))
                    continue
                # A stack is not "several single-image calls": it is ONE turn
                # carrying every slice, so it takes the other builder. Length is
                # the discriminator, so the single-slice path is untouched.
                if len(images) > 1:
                    messages = prompts.build_stack_messages(
                        features[t["feature"]], images, t["context"],
                        output_mode=output_mode,
                    )
                else:
                    messages = prompts.build_medgemma_messages(
                        features[t["feature"]], images[0], t["context"],
                        few_shot=few_shot_by_feature.get(t["feature"]),
                        output_mode=output_mode,
                    )
                batch_messages.append(messages)
                batch_tasks.append({**t, "input_text": prompts.messages_to_text(messages)})

            if observe_first and batch_observe:
                obs_raws = generate(batch_observe)
                if len(obs_raws) != len(batch_observe):
                    raise RuntimeError(f"backend returned {len(obs_raws)} observation(s) for "
                                       f"{len(batch_observe)} prompt(s)")
                for om, obs_raw, t in zip(batch_observe, obs_raws, batch_tasks):
                    t["observation"] = _answer_region(obs_raw).strip()
                    msgs = prompts.build_followup_messages(om, t["observation"], features[t["feature"]])
                    batch_messages.append(msgs)
                    t["input_text"] = prompts.messages_to_text(msgs)
            if not batch_messages:
                continue

            raws = generate(batch_messages)
            if len(raws) != len(batch_tasks):  # a backend that drops/reorders would misattribute every row
                raise RuntimeError(
                    f"backend returned {len(raws)} output(s) for a batch of {len(batch_tasks)} prompt(s); "
                    "outputs must be one-per-prompt and in order"
                )

            for t, raw in zip(batch_tasks, raws):
                fcfg = features[t["feature"]]
                thinking = extract_thinking(raw)  # full chain-of-thought (richer than `reason`)
                ranking = ""
                if output_mode == "ranked":
                    label, ranking = parse_ranking(raw, fcfg["label_options"])
                    reason = _answer_region(raw).strip()  # keep the prose for review
                elif output_mode == "free_text":
                    # No vocabulary was offered, so there is nothing to parse and
                    # nothing to score: the answer IS the prose, and it lands in
                    # `reason` because that is the field review_server renders.
                    # `parsed_label`/`correct` stay blank rather than being filled
                    # with a guess -- this arm is read by a human, not scored.
                    label, reason = "", _answer_region(raw).strip()
                else:
                    label, reason = parse_answer(raw, fcfg["label_options"])
                if label == "PARSE_FAILED" or (output_mode != "label" and is_degenerate(raw)):
                    truncated = ("<unused94>" in raw) and not any(m in raw for m in THINK_END_MARKERS)
                    degenerate = is_degenerate(raw)
                    hint = ("  (thinking block truncated -- raise --max-new-tokens)" if truncated else
                            "  (degenerate repetition loop -- raise --repetition-penalty / "
                            "lower --no-repeat-ngram-size)" if degenerate else "")
                    log.warning("%s %s / %s%s",
                               "DEGENERATE OUTPUT" if degenerate and label != "PARSE_FAILED" else "PARSE_FAILED",
                               t["case_id"], t["feature"], hint)

                gt = t["gt"]
                # label_options already use the assessment vocabulary, so a direct
                # case-insensitive match is the score (no mapping needed).
                scorable = has_gt(gt) and label not in ("", "PARSE_FAILED")
                correct = (label.lower() == gt.strip().lower()) if scorable else ""

                writer.writerow({
                    "case_id": t["case_id"],
                    "feature_name": t["feature"],
                    "plane": t["plane"],
                    "modality": t["modality"],
                    "image_path": t["image_path"],
                    # what the model actually saw -- differs from image_path whenever
                    # the --use-contour overlay swap above succeeded.
                    "fed_image_path": str(t["fed_paths"][0]),
                    "stack_paths": ";".join(str(p) for p in t["fed_paths"]) if len(t["fed_paths"]) > 1 else "",
                    "stack_size": len(t["fed_paths"]) if len(t["fed_paths"]) > 1 else "",
                    "observation": t.get("observation", ""),
                    "has_contour": t["has_contour"],
                    "model_id": model_id,
                    "num_few_shot": num_few_shot,
                    "use_contour": use_contour,
                    "input_text": t["input_text"],
                    "raw_output": raw,
                    "thinking": thinking,
                    "parsed_label": label,
                    "reason": reason,
                    "ranking": ranking,
                    "ground_truth_label": gt,
                    "correct": correct,
                })
                log.info("%s / %s [%s] -> %s (gt=%s)",
                         t["case_id"], t["feature"], t["plane"] or "?", label, gt or "?")
            # Flush once per batch (not per row): the file stays resume-safe at
            # batch granularity, which is all a killed job can lose.
            fh.flush()

            n_done += len(batch_tasks)
            rate = n_done / max(time.perf_counter() - t_start, 1e-9)
            log.info("batch %d/%d done -- %d/%d image(s), %.2f img/s, ~%.1f min left",
                     bi + 1, n_batches, n_done, len(tasks), rate,
                     (len(tasks) - n_done) / rate / 60 if rate > 0 else float("nan"))

    log.info("done -> %s", out_path)


# ---------------------------------------------------------------------------
# Combining shards / aggregation
# ---------------------------------------------------------------------------
def load_inference_rows(inference_csvs: List[Path] | Path) -> pd.DataFrame:
    """One or more per-image CSVs -> a single de-duplicated per-image frame.

    Shards from a multi-GPU run are disjoint by construction, but we still drop
    duplicate (case, feature, image) rows so an overlapping re-run can't
    double-count a vote."""
    paths = [inference_csvs] if isinstance(inference_csvs, Path) else list(inference_csvs)
    frames = [pd.read_csv(p, dtype=str).fillna("") for p in paths]
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    if len(paths) > 1:
        before = len(df)
        df = df.drop_duplicates(subset=["case_id", "feature_name", "image_path"], keep="first")
        log.info("combined %d shard file(s): %d row(s), %d after de-duplication",
                 len(paths), before, len(df))
    return df


def combine_results(inference_csvs: List[Path] | Path, out_path: Path) -> None:
    """Merge shard CSVs into ONE per-image CSV, keeping every column.

    Unlike aggregate_results (which majority-votes down to one row per
    (case, feature) and so drops image_path / input_text / reason), this keeps
    the per-image rows intact -- which is what review_server.py needs to show
    each image next to its prediction. Use this on a sharded multi-GPU run
    before opening the viewer."""
    df = load_inference_rows(inference_csvs)
    if df.empty:
        log.warning("inference results CSV is empty")
        return
    # Preserve the canonical column order; keep any extra columns at the end so
    # nothing is silently dropped from an older or hand-edited CSV.
    ordered = [c for c in INFERENCE_FIELDS if c in df.columns]
    df = df[ordered + [c for c in df.columns if c not in ordered]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    log.info("combined %d per-image row(s) -> %s", len(df), out_path)
    if "image_path" not in df.columns:
        log.warning("no image_path column -- review_server.py will not be able to show images")


def reparse_results(inference_csvs: List[Path] | Path, config_path: Path,
                    out_path: Path, output_mode: str) -> None:
    """Re-run ONLY the parsing over an existing per-image CSV.

    `raw_output` is the model's full reply, so a parser fix (a new ASSESSMENT
    separator, say) can be applied to a finished run without paying for
    generation again. Rewrites parsed_label / reason / ranking / correct and
    leaves every other column -- prompts, images, raw_output -- untouched.

    Reports how many rows changed, so a "fix" that silently rewrites labels it
    was not meant to touch is visible rather than assumed."""
    df = load_inference_rows(inference_csvs)
    if df.empty:
        log.warning("inference results CSV is empty")
        return
    if "raw_output" not in df.columns:
        raise SystemExit(f"{out_path}: input CSV has no raw_output column -- nothing to reparse")

    features = load_feature_config(config_path)
    for col in ("parsed_label", "reason", "ranking", "correct"):
        if col not in df.columns:
            df[col] = ""

    changed = rescued = lost = 0
    for i, row in df.iterrows():
        feat = row["feature_name"]
        if feat not in features:
            raise SystemExit(f"row {i}: feature {feat!r} is not in the config "
                             f"(have {sorted(features)}) -- wrong --config?")
        options = features[feat]["label_options"]
        raw = row["raw_output"]

        ranking = ""
        if output_mode == "ranked":
            label, ranking = parse_ranking(raw, options)
            reason = _answer_region(raw).strip()
        elif output_mode == "free_text":
            label, reason = "", _answer_region(raw).strip()
        else:
            label, reason = parse_answer(raw, options)

        gt = row.get("ground_truth_label", "")
        scorable = has_gt(gt) and label not in ("", "PARSE_FAILED")
        before = row["parsed_label"]
        if label != before:
            changed += 1
            rescued += before == "PARSE_FAILED" and label != "PARSE_FAILED"
            lost += before != "PARSE_FAILED" and label == "PARSE_FAILED"
        df.at[i, "parsed_label"] = label
        df.at[i, "reason"] = reason
        df.at[i, "ranking"] = ranking
        # str(), not the bool: the frame is all-str (dtype=str on read), and infer
        # writes "True"/"False" through csv.DictWriter anyway.
        df.at[i, "correct"] = str(label.lower() == str(gt).strip().lower()) if scorable else ""

    ordered = [c for c in INFERENCE_FIELDS if c in df.columns]
    df = df[ordered + [c for c in df.columns if c not in ordered]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    still = int((df["parsed_label"] == "PARSE_FAILED").sum())
    log.info("reparsed %d row(s) in --output-mode %s -> %s", len(df), output_mode, out_path)
    log.info("  %d label(s) changed (%d rescued from PARSE_FAILED, %d newly failing); "
             "%d still PARSE_FAILED", changed, rescued, lost, still)


def aggregate_results(inference_csvs: List[Path] | Path, out_path: Path) -> None:
    """Read one or more inference_results CSVs (one row per image) and write
    results_sanity.csv with majority-voted labels per (case_id, feature) across
    all images/planes.

    Accepts several inputs so a sharded multi-GPU run (one CSV per GPU) can be
    aggregated directly -- the shards are disjoint by construction, but we still
    drop duplicate (case, feature, image) rows so a re-run overlap can't
    double-count a vote."""
    df = load_inference_rows(inference_csvs)
    if df.empty:
        log.warning("inference results CSV is empty")
        return

    aggregated = []
    for (case_id, feature), group in df.groupby(["case_id", "feature_name"]):
        labels = group["parsed_label"].tolist()
        final = aggregate(labels)
        gt = group["ground_truth_label"].iloc[0]  # assume all images for a (case, feature) have the same gt
        correct = (final.lower() == gt.strip().lower()) if has_gt(gt) and final != "PARSE_FAILED" else ""

        # Per-image labels and raw outputs, one per image in the group.
        per_img = ";".join(group["parsed_label"].tolist())
        num_correct = sum(1 for l in labels if l.lower() == gt.strip().lower()) if has_gt(gt) else 0
        raws = " ||| ".join(group["raw_output"].tolist())

        # Run config carried through from the per-image rows, so the aggregate
        # says which model / prompt setup produced it. Joined over the distinct
        # values in the group, so a file mixing runs shows both rather than
        # silently reporting the first. Blank for pre-schema inputs.
        def cfg(col: str) -> str:
            if col not in group.columns:
                return ""
            return ";".join(sorted({str(v).strip() for v in group[col] if str(v).strip()}))

        aggregated.append({
            "case_id": case_id,
            "feature_name": feature,
            "num_images_used": len(group),
            "per_image_labels": per_img,
            "num_images_correct": num_correct,
            "raw_output": raws,
            "parsed_label": final,
            "ground_truth_label": gt,
            "correct": correct,
            "model_id": cfg("model_id"),
            "num_few_shot": cfg("num_few_shot"),
            "use_contour": cfg("use_contour"),
            # How many of this group's images really carried a contour overlay
            # (can be < num_images_used when an _overlay was missing).
            "num_images_with_contour": sum(
                1 for v in group.get("has_contour", []) if str(v).strip().lower() in {"true", "1"}
            ),
        })

    df_agg = pd.DataFrame(aggregated, columns=RESULT_FIELDS)
    df_agg.to_csv(out_path, index=False)
    log.info("aggregated %d (case, feature) pairs -> %s", len(aggregated), out_path)


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------
def evaluate(results_csv: Path, config_path: Optional[Path]) -> None:
    df = pd.read_csv(results_csv, dtype=str).fillna("")
    scored = df[df["ground_truth_label"].map(has_gt)].copy()
    if scored.empty:
        print("No rows with a known ground_truth_label -- nothing to score.")
        return
    scored["is_correct"] = scored["correct"].astype(str).str.lower().isin({"true", "1"})
    scored["nimg"] = pd.to_numeric(scored["num_images_used"], errors="coerce").fillna(0).astype(int)

    def bucket(n: int) -> str:
        return "1" if n == 1 else "2" if n == 2 else "3-4" if n >= 3 else "0"

    print(f"\n=== Overall ===  n={len(scored)}  accuracy={scored['is_correct'].mean():.3f}"
          f"  parse_failures={(scored['parsed_label'] == 'PARSE_FAILED').sum()}")

    for feat, g in scored.groupby("feature_name"):
        print(f"\n=== {feat} ===  n={len(g)}  accuracy={g['is_correct'].mean():.3f}"
              f"  parse_failures={(g['parsed_label'] == 'PARSE_FAILED').sum()}")
        cm = pd.crosstab(g["ground_truth_label"], g["parsed_label"])
        print("confusion (rows=truth, cols=pred):")
        print(cm.to_string())

    # Multi-image diagnostic: does aggregating more views help or hurt?
    print("\n=== Accuracy by num_images_used (aggregation diagnostic) ===")
    scored["bucket"] = scored["nimg"].map(bucket)
    by = scored.groupby("bucket")["is_correct"].agg(["count", "mean"]).rename(columns={"mean": "accuracy"})
    print(by.to_string())


# ---------------------------------------------------------------------------
# Quick ad-hoc test  (no CSV / YAML needed -- just a prompt + image(s))
# ---------------------------------------------------------------------------
def run_quick(
    generate: Generate,
    image_paths: List[Path],
    prompt: str,
    repeat: int = 1,
    batch_size: int = 1,
) -> None:
    """Run a single free-form prompt against one or more images, one image per
    call (same "one image per inference" contract as the rest of the script).
    Prints the raw model output and wall-clock time for each call -- handy for
    a quick runtime/sanity check without needing metadata.csv or the feature
    YAML config.

    `repeat` re-runs the SAME image+prompt N times, useful for timing (e.g.
    measuring steady-state latency after the first, slower, "warm-up" call).
    `batch_size` sends that many copies of the prompt in one call -- the quickest
    way to measure the throughput gain from batching before committing to a
    --batch-size for a real infer run. Always discard the first (warm-up) run.
    """
    for img_path in image_paths:
        try:
            image = to_jpeg_rgb(img_path)
        except Exception as e:  # noqa: BLE001 -- missing/unreadable image
            print(f"[{img_path}] could not load image: {e}")
            continue

        messages = [{
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
        }]
        for i in range(repeat):
            t0 = time.perf_counter()
            # batch of `batch_size` copies of the same prompt: with batch_size > 1
            # this measures per-image throughput at that batch size, which is the
            # number to compare against batch 1 when picking --batch-size.
            raws = generate([messages] * batch_size)
            dt = time.perf_counter() - t0
            tag = f"{img_path.name}" + (f" (run {i + 1}/{repeat})" if repeat > 1 else "")
            if batch_size > 1:
                print(f"[{tag}] batch={batch_size}  {dt:.2f}s total, "
                      f"{dt / batch_size:.2f}s/image, {batch_size / dt:.2f} img/s -> {raws[0]}")
            else:
                print(f"[{tag}] {dt:.2f}s -> {raws[0]}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=["infer", "combine", "reparse", "aggregate", "eval", "quick"],
                    required=True,
                    help="'reparse' re-runs only the parser over an existing per-image CSV's "
                         "raw_output (no model, no GPU) -- use it after a parser fix")
    ap.add_argument("--metadata", type=Path, help="metadata CSV (infer mode)")
    ap.add_argument("--inference-results", type=Path, nargs="+",
                    help="per-image results CSV(s) (combine/aggregate mode); pass every shard file "
                         "from a multi-GPU run and they are merged first")
    ap.add_argument("--results", type=Path, default=Path("results_sanity.csv"),
                    help="results CSV (eval mode input, or aggregate mode output)")
    ap.add_argument("--config", type=Path, default=Path("feature_prompts.yaml"),
                    help="feature config YAML")
    ap.add_argument("--out", type=Path,
                    help="output CSV (infer: default inference_results.csv; aggregate: default --results)")
    # model / decoding
    ap.add_argument("--model-id", default="google/medgemma-1.5-4b-it",
                    help="default 4B; pass google/medgemma-27b-it for a comparison run (see load_model)")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--repetition-penalty", type=float, default=1.1,
                    help="greedy decoding has no built-in escape from a repeated phrase; this "
                         "penalizes reusing already-generated tokens. Set to 1.0 to disable. "
                         "Was needed on the STACK arm, where a long multi-image prompt could push "
                         "greedy decoding into looping the same sentence until --max-new-tokens cut it off")
    ap.add_argument("--no-repeat-ngram-size", type=int, default=0,
                    help="hard-forbid regenerating any exact N-token run (HF backend only; vLLM has "
                         "no equivalent). 0 disables. This is what actually breaks a repetition loop; "
                         "--repetition-penalty only makes one less likely to start")
    ap.add_argument("--max-slices", type=int, default=85,
                    help="--input-mode stack only: also sets the vLLM backend's per-prompt image "
                         "limit, so it must be >= the largest stack_size this run will send")
    # throughput
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = greedy (deterministic, the default). > 0 = sampling: each run can give a "
                         "different answer. Used for stability repeats. HF backend only.")
    ap.add_argument("--top-p", type=float, default=0.95,
                    help="nucleus sampling cut-off, used only when --temperature > 0")
    ap.add_argument("--seed", type=int, default=None,
                    help="random seed for sampling (set it per repeat so each repeat differs but is reproducible)")
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf",
                    help="hf: in-process transformers with static batching (no extra deps). "
                         "vllm: continuous batching + paged KV cache, faster but needs vllm installed "
                         "and a large --batch-size to pay off")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="images per generate() call. 1 = the old row-by-row behaviour. "
                         "8-32 is a good range for the 4B on an 80GB A100 (hf); 256+ for vllm. "
                         "Measure first with --mode quick --batch-size N --repeat 3")
    ap.add_argument("--shard-index", type=int, default=0,
                    help="this process's shard (0-based); see --num-shards")
    ap.add_argument("--num-shards", type=int, default=1,
                    help="split the metadata across N processes (one per GPU) for data-parallel "
                         "inference. Each shard MUST get its own --out; aggregate all shard CSVs "
                         "afterwards with --mode aggregate --inference-results <all shards>")
    # prompt context
    ap.add_argument("--use-contour", action="store_true",
                    help="feed the radiologist red-contour '_overlay' image and tell the model about it")
    ap.add_argument("--location-cols", nargs="*", default=["skeletal_location", "location_within_bone"],
                    help="metadata columns joined into the lesion-location phrase (added by preprocess --clinical-csv)")
    ap.add_argument("--num-few-shot", type=int, default=0,
                    help="prepend up to N labeled example turns per feature from the YAML 'examples:' block "
                         "(0 = zero-shot; example images are auto-excluded from inference)")
    ap.add_argument("--observe-first", action="store_true",
                    help="Two calls per image: the model first describes the image in open words "
                         "(no feature vocabulary), then answers the feature prompt as a follow-up "
                         "in the same conversation. Label mode, zero-shot, single slice only")
    ap.add_argument("--input-mode", choices=["slice", "stack"], default="slice",
                    help="'slice' = one image per call (default). 'stack' = every slice of a run "
                         "in ONE call, reassembled from the stack_pos/stack_size columns that "
                         "preprocess writes under slice_mode: stack. Zero-shot only")
    ap.add_argument("--output-mode", choices=["label", "free_text", "ranked"], default="label",
                    help="'label' = forced choice from the YAML label_options (default, scored). "
                         "'free_text' = no vocabulary offered; the model describes the feature in "
                         "prose, which lands in the `reason` column with parsed_label/correct left "
                         "blank because there is nothing to score. "
                         "'ranked' = same prose reasoning, but ASSESSMENT orders ALL the "
                         "label_options best-first ('a > b > c'); parsed_label is the head and "
                         "`ranking` the whole chain. Supports --num-few-shot (unlike free_text): "
                         "each exemplar's own ranked-format answer is built from its YAML "
                         "label/reason (or an explicit `ranking:`/`lesion:`/`observations:`/"
                         "`reasoning:` override -- see resolve_few_shot)")
    # quick mode
    ap.add_argument("--image", type=Path, nargs="+",
                    help="one or more image paths (quick mode); each is sent in its own call")
    ap.add_argument("--prompt", type=str, help="free-form text prompt (quick mode)")
    ap.add_argument("--repeat", type=int, default=1,
                    help="repeat the same image+prompt N times (quick mode; useful for timing runs)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise SystemExit(f"--shard-index must be in [0, {args.num_shards}) for --num-shards {args.num_shards}")

    if args.mode == "infer":
        if not args.metadata:
            raise SystemExit("--metadata is required for --mode infer")
        out = args.out or Path("inference_results.csv")
        if args.num_shards > 1:
            # Shards append concurrently; sharing one --out would interleave
            # half-written rows. Give each its own file, aggregate afterwards.
            out = out.with_name(f"{out.stem}.shard{args.shard_index}{out.suffix}")
            log.info("sharded run -> writing %s", out)
        if args.seed is not None:
            import random
            import torch
            random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
        generate = make_generate(args.backend, args.model_id, args.max_new_tokens, args.num_few_shot,
                                 repetition_penalty=args.repetition_penalty,
                                 no_repeat_ngram_size=args.no_repeat_ngram_size,
                                 max_images_per_prompt=args.max_slices if args.input_mode == "stack" else 1,
                                 temperature=args.temperature, top_p=args.top_p)
        infer(args.metadata, args.config, out, generate,
              use_contour=args.use_contour, location_cols=args.location_cols,
              num_few_shot=args.num_few_shot, model_id=args.model_id,
              batch_size=args.batch_size,
              shard_index=args.shard_index, num_shards=args.num_shards,
              output_mode=args.output_mode, input_mode=args.input_mode,
              observe_first=args.observe_first)
    elif args.mode == "combine":
        if not args.inference_results:
            raise SystemExit("--inference-results is required for --mode combine")
        if not args.out:
            raise SystemExit("--out is required for --mode combine (the merged per-image CSV)")
        combine_results(args.inference_results, args.out)
    elif args.mode == "reparse":
        if not args.inference_results:
            raise SystemExit("--inference-results is required for --mode reparse")
        if not args.out:
            # In-place would destroy the only copy of the old labels if the new
            # parser is worse; make the user name the output.
            raise SystemExit("--out is required for --mode reparse (pass the same path as "
                             "--inference-results to overwrite deliberately)")
        reparse_results(args.inference_results, args.config, args.out, args.output_mode)
    elif args.mode == "aggregate":
        if not args.inference_results:
            raise SystemExit("--inference-results is required for --mode aggregate")
        aggregate_results(args.inference_results, args.out or args.results)
    elif args.mode == "quick":
        if not args.image or not args.prompt:
            raise SystemExit("--image and --prompt are required for --mode quick")
        generate = make_generate(args.backend, args.model_id, args.max_new_tokens, args.num_few_shot,
                                 repetition_penalty=args.repetition_penalty,
                                 no_repeat_ngram_size=args.no_repeat_ngram_size,
                                 max_images_per_prompt=max(1, len(args.image)))
        run_quick(generate, args.image, args.prompt, repeat=args.repeat, batch_size=args.batch_size)
    else:
        evaluate(args.results, args.config)


if __name__ == "__main__":
    main()