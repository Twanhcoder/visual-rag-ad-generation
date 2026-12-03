#!/usr/bin/env python3
"""Recompute Tables 2 and 3 of the paper from the per-image scores in evaluation/scores/.

No GPU, model, image or API key is needed: only the standard library and scipy.

Conventions (identical to the paper):
  - Delta = condition - M0 of the same configuration, paired by (brief_id, seed_index).
  - Paired t-test; markers *** p<0.001, ** p<0.01, * p<0.05, ns otherwise.
  - SD is the population standard deviation (ddof = 0), as printed in the paper.
  - Fail% = share of images with ImageReward < -1.
  - TIFA excludes images scored exactly 0.0 (scorer failures, see Sec. 2.6);
    TIFA deltas use the pairs where both images are valid.

Usage:
    python evaluation/reproduce_paper_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev

from scipy.stats import ttest_rel

SCORES = Path(__file__).resolve().parent / "scores"

CONFIGS = {
    "V1": {"M0": "m0_cfg65", "M1": "m1", "M2": "m2", "M3": "m3", "tifa": "tifa_rs1"},
    "V2": {"M0": "m0_v2_cfg65", "M1": "m1_v2", "M2": "m2_v2", "M3": "m3_v2", "tifa": "tifa_rs2"},
    "V3": {"M0": "m0_v3_cfg65", "M1": "m1_v3", "M2": "m2_v3", "M3": "m3_v3", "tifa": "tifa_rs3"},
}
TABLE3 = [("M2", "0.80", "m2_v2"), ("M2", "0.40", "m2_early04"),
          ("M3", "0.80", "m3_v2"), ("M3", "0.40", "m3_early04")]


def load(stem: str) -> list[dict]:
    return json.loads((SCORES / f"{stem}_scores.json").read_text(encoding="utf-8"))


def by_key(rows: list[dict], field: str) -> dict[tuple[int, int], float]:
    return {(r["brief_id"], r["seed_index"]): r[field] for r in rows if r.get(field) is not None}


def marker(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def delta(base: dict, cond: dict) -> str:
    keys = sorted(base.keys() & cond.keys())
    a = [cond[k] for k in keys]
    b = [base[k] for k in keys]
    p = ttest_rel(a, b).pvalue
    return f"{mean(a) - mean(b):+.3f} {marker(p)}"


def metric_columns(base_rows: list[dict] | None, rows: list[dict]) -> list[str]:
    clip = by_key(rows, "clipscore")
    reward = by_key(rows, "imagereward")
    fail = 100 * sum(v < -1 for v in reward.values()) / len(reward)
    out = [f"{mean(clip.values()):.2f} ± {pstdev(clip.values()):.2f}"]
    out.append(delta(by_key(base_rows, "clipscore"), clip) if base_rows else "-")
    out.append(f"{mean(reward.values()):+.3f} ± {pstdev(reward.values()):.3f}")
    out.append(delta(by_key(base_rows, "imagereward"), reward) if base_rows else "-")
    out.append(f"{fail:.0f}%")
    return out


def print_row(cells: list[str]) -> None:
    print("| " + " | ".join(cells) + " |")


def table2() -> None:
    print("Table 2. Automatic metrics by condition and pipeline configuration\n")
    print_row(["Ver.", "Cond.", "CLIPScore", "Δ", "ImageReward", "Δ", "Fail%", "TIFA (n)", "Δ"])
    print_row(["---"] * 9)
    for version, files in CONFIGS.items():
        base = load(files["M0"])
        tifa_rows = load(files["tifa"])
        tifa = {
            cond: {
                (r["brief_id"], r["seed_index"]): r["tifa"]
                for r in tifa_rows
                if r["method"] == cond and r.get("tifa") not in (None, 0, 0.0)
            }
            for cond in ("M0", "M1", "M2", "M3")
        }
        for cond in ("M0", "M1", "M2", "M3"):
            cols = metric_columns(None if cond == "M0" else base, load(files[cond]))
            values = tifa[cond]
            cols.append(f"{mean(values.values()):.3f} ({len(values)})")
            cols.append("-" if cond == "M0" else delta(tifa["M0"], values))
            print_row([version, cond, *cols])


def table3() -> None:
    print("\nTable 3. Effect of end_at with the IP-Adapter weight fixed at 0.3, V2 prompts\n")
    print_row(["Condition", "end_at", "CLIPScore", "Δ vs M0", "ImageReward", "Δ vs M0", "Fail%"])
    print_row(["---"] * 7)
    base = load(CONFIGS["V2"]["M0"])
    print_row(["M0", "-", *metric_columns(None, base)])
    for cond, end_at, stem in TABLE3:
        print_row([cond, end_at, *metric_columns(base, load(stem))])


if __name__ == "__main__":
    table2()
    table3()
