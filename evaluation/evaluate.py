#!/usr/bin/env python3
"""
Evaluate generated images with CLIPScore and ImageReward — works for any condition.

Conditions (from outputs/prompts.json):
  M0_text_only  → M0    (text-only baseline, no reference)
  M1_random     → M1    (random reference image)
  M2_top1       → M2    (top-1 retrieval)
  M3_topk       → M3    (top-k retrieval)

Usage:
  evaluate.py                          # evaluate every condition that has images
  evaluate.py --conditions M1_random   # one condition
  evaluate.py --conditions M1_random,M2_top1,M3_topk

Reads:  outputs/prompts.json (brief_id, positive_prompt, output_path, condition, seed_index)
Writes (per condition):
  evaluation/{m}_scores.json   — per-image scores
  evaluation/{m}_summary.json  — mean ± std
  evaluation/{m}_analysis.md   — written interpretation
Writes (combined, when ≥2 conditions evaluated):
  evaluation/comparison_summary.json
  evaluation/comparison.md
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path
from statistics import mean, stdev

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
PROMPTS_FILE = ROOT / "outputs" / "prompts.json"
IMG_BASE = ROOT
EVAL_DIR = ROOT / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

# condition name in prompts.json → short method label used in filenames/tables
CONDITION_LABELS = {
    "M0_text_only": "M0",
    "M1_random": "M1",
    "M2_top1": "M2",
    "M3_topk": "M3",
}
CONDITION_DESC = {
    "M0_text_only": "text-only baseline (không ảnh tham chiếu)",
    "M1_random": "random reference (ảnh tham chiếu ngẫu nhiên)",
    "M2_top1": "top-1 retrieval (1 ảnh tham chiếu giống nhất)",
    "M3_topk": "top-k retrieval (k ảnh tham chiếu giống nhất)",
}


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate images with CLIPScore + ImageReward")
    ap.add_argument(
        "--conditions",
        default=None,
        help="Comma-separated condition names (default: all conditions that have images on disk)",
    )
    ap.add_argument(
        "--prompts",
        default=str(PROMPTS_FILE),
        help="Path to prompts JSON (default: outputs/prompts.json = V1). Use outputs/prompts_v2.json for V2.",
    )
    ap.add_argument(
        "--suffix",
        default="",
        help="Filename suffix for outputs, e.g. '_v2' → m0_v2_scores.json (default: '' = V1, overwrites V1 files).",
    )
    return ap.parse_args()


# ── Load prompts, group by condition ────────────────────────────────────────────
def load_jobs_by_condition(prompts_file=PROMPTS_FILE):
    with open(prompts_file) as f:
        all_prompts = json.load(f)
    by_cond: dict[str, list] = {}
    for p in all_prompts:
        by_cond.setdefault(p.get("condition"), []).append(p)
    return by_cond


def jobs_have_images(jobs) -> int:
    """Count how many jobs have their output image present on disk."""
    n = 0
    for job in jobs:
        rel = job["output_path"]
        path = rel if os.path.isabs(rel) else str(IMG_BASE / rel)
        if Path(path).exists():
            n += 1
    return n


# ── Models (loaded once, reused across conditions) ──────────────────────────────
def load_models():
    print("Loading CLIP model (ViT-B/32, OpenAI weights) …")
    import torch
    import open_clip
    from PIL import Image

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"  Device: {device}")

    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device=device
    )
    clip_model.eval()
    clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")

    print("Loading ImageReward model …")
    import ImageReward as ir_lib

    reward_model = ir_lib.load("ImageReward-v1.0")
    reward_model.eval()
    print("  ImageReward ready\n")

    def compute_clipscore(image_path: str, prompt: str) -> float:
        """Cosine similarity * 100, clamped to [0,100] — CLIPScore (Hessel et al. 2021)."""
        img = clip_preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
        tok = clip_tokenizer([prompt]).to(device)
        with torch.no_grad():
            img_feat = clip_model.encode_image(img)
            txt_feat = clip_model.encode_text(tok)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            score = (img_feat @ txt_feat.T).squeeze().item()
        return max(0.0, score) * 100.0

    def compute_imagereward(image_path: str, prompt: str) -> float:
        with torch.no_grad():
            return float(reward_model.score(prompt, image_path))

    return compute_clipscore, compute_imagereward


# ── Evaluate one condition ──────────────────────────────────────────────────────
def evaluate_condition(condition, jobs, compute_clipscore, compute_imagereward, suffix=""):
    method = CONDITION_LABELS.get(condition, condition)
    print(f"\n{'='*52}\n  Evaluating {method} ({condition}) — {len(jobs)} jobs\n{'='*52}")

    results, clip_scores, ir_scores = [], [], []

    for i, job in enumerate(jobs, 1):
        rel = job["output_path"]
        path = rel if os.path.isabs(rel) else str(IMG_BASE / rel)
        if not Path(path).exists():
            print(f"  [{i:3d}/{len(jobs)}] MISSING: {rel}")
            continue

        prompt = job["positive_prompt"]
        brief_id = job["brief_id"]
        seed_idx = job.get("seed_index", "?")

        cs = compute_clipscore(path, prompt)
        ir = compute_imagereward(path, prompt)
        clip_scores.append(cs)
        ir_scores.append(ir)

        results.append({
            "brief_id": brief_id,
            "method": method,
            "seed_index": seed_idx,
            "output_path": rel,
            "clipscore": round(cs, 4),
            "imagereward": round(ir, 4),
            "prompt": prompt[:200],
        })
        print(f"  [{i:3d}/{len(jobs)}] brief={brief_id:02d} seed={seed_idx}  CLIP={cs:6.2f}  IR={ir:+.4f}")

    n = len(results)
    if n == 0:
        print(f"  No images found for {condition} — skipped.")
        return None

    cs_mean = mean(clip_scores)
    cs_std = stdev(clip_scores) if n > 1 else 0.0
    ir_mean = mean(ir_scores)
    ir_std = stdev(ir_scores) if n > 1 else 0.0

    scores_file = EVAL_DIR / f"{method.lower()}{suffix}_scores.json"
    summary_file = EVAL_DIR / f"{method.lower()}{suffix}_summary.json"
    analysis_file = EVAL_DIR / f"{method.lower()}{suffix}_analysis.md"

    with open(scores_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    summary = {
        "method": method,
        "condition": condition,
        "n_images": n,
        "clipscore": {"mean": round(cs_mean, 4), "std": round(cs_std, 4)},
        "imagereward": {"mean": round(ir_mean, 4), "std": round(ir_std, 4)},
    }
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    analysis = f"""# {method} — Evaluation Analysis

Phương án: **{condition}** — {CONDITION_DESC.get(condition, '')}

## Kết quả đo lường (n={n} ảnh)

| Metric | Mean | Std |
|---|---|---|
| CLIPScore | {cs_mean:.2f} | {cs_std:.2f} |
| ImageReward | {ir_mean:.4f} | {ir_std:.4f} |

## Nhận xét

### CLIPScore = {cs_mean:.2f} ± {cs_std:.2f}

CLIPScore đo độ tương đồng giữa ảnh sinh và prompt văn bản (thang 0–100, cosine similarity của CLIP ViT-B/32 × 100). Ngưỡng tham khảo (Hessel et al., 2021): ảnh thực ~35–40, ảnh sinh tốt ~25–35.

### ImageReward = {ir_mean:.4f} ± {ir_std:.4f}

ImageReward là điểm "sở thích con người" (RLHF), trung tâm ~0. Dương = tốt hơn mức trung bình, âm = kém hơn.
"""
    with open(analysis_file, "w", encoding="utf-8") as f:
        f.write(analysis)

    print(f"\n  Saved → {scores_file.name}, {summary_file.name}, {analysis_file.name}")
    print(f"  {method}: CLIPScore {cs_mean:.2f} ± {cs_std:.2f}  |  ImageReward {ir_mean:+.4f} ± {ir_std:.4f}")
    return summary


# ── Combined comparison across conditions ───────────────────────────────────────
def write_comparison(summaries, suffix=""):
    summaries = [s for s in summaries if s]
    if len(summaries) < 2:
        return
    order = {"M0": 0, "M1": 1, "M2": 2, "M3": 3}
    summaries.sort(key=lambda s: order.get(s["method"], 99))

    comp_json = EVAL_DIR / f"comparison{suffix}_summary.json"
    with open(comp_json, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    m0 = next((s for s in summaries if s["method"] == "M0"), None)
    rows = []
    for s in summaries:
        m = s["method"]
        cs = s["clipscore"]
        ir = s["imagereward"]
        if m0 and m != "M0":
            d_cs = cs["mean"] - m0["clipscore"]["mean"]
            d_ir = ir["mean"] - m0["imagereward"]["mean"]
            delta = f"CLIP {d_cs:+.2f}, IR {d_ir:+.4f}"
        else:
            delta = "— (baseline)" if m == "M0" else "—"
        rows.append(
            f"| {m} | {s['condition']} | {s['n_images']} | "
            f"{cs['mean']:.2f} ± {cs['std']:.2f} | {ir['mean']:+.4f} ± {ir['std']:.4f} | {delta} |"
        )

    comp_md = EVAL_DIR / f"comparison{suffix}.md"
    with open(comp_md, "w", encoding="utf-8") as f:
        f.write(
            "# So sánh các phương án — CLIPScore & ImageReward\n\n"
            "| Method | Condition | n | CLIPScore | ImageReward | Δ so với M0 |\n"
            "|---|---|---|---|---|---|\n"
            + "\n".join(rows)
            + "\n\n"
            "## Diễn giải\n\n"
            "- **CLIPScore** đo độ bám prompt (nội dung). **ImageReward** đo chất lượng theo human preference.\n"
            "- Δ dương ở M1/M2/M3 so với M0 = phương án dùng ảnh tham chiếu tốt hơn baseline text-only.\n"
            "- Kỳ vọng giả thuyết Visual RAG: **M2/M3 (retrieval) > M1 (random) > M0 (text-only)**.\n"
        )

    print(f"\n{'='*52}\n  Comparison saved → comparison.md, comparison_summary.json\n{'='*52}")
    for r in rows:
        print("  " + r)


# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    by_cond = load_jobs_by_condition(args.prompts)
    suffix = args.suffix

    if args.conditions:
        wanted = [c.strip() for c in args.conditions.split(",")]
    else:
        # default: every known condition that has at least one image on disk
        wanted = [c for c in CONDITION_LABELS if c in by_cond and jobs_have_images(by_cond[c]) > 0]
        if not wanted:
            print("No conditions with generated images found. Nothing to evaluate.")
            return

    print(f"Conditions to evaluate: {', '.join(wanted)}")

    compute_clipscore, compute_imagereward = load_models()

    summaries = []
    for cond in wanted:
        jobs = by_cond.get(cond)
        if not jobs:
            print(f"\n  Condition '{cond}' not found in prompts.json — skipped.")
            continue
        summaries.append(evaluate_condition(cond, jobs, compute_clipscore, compute_imagereward, suffix))

    write_comparison(summaries, suffix)
    print("\nDone.")


if __name__ == "__main__":
    main()
