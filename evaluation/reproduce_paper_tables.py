#!/usr/bin/env python3
"""Recompute Tables 2 and 3 and the brief-level tests of Sec. 2.5 and 3.2 from evaluation/scores/.

No GPU, model, image or API key is needed: only the standard library and scipy.

Conventions (identical to the paper):
  - Delta = condition - M0 of the same configuration, paired by (brief_id, seed_index).
  - Paired t-test; markers *** p<0.001, ** p<0.01, * p<0.05, ns otherwise.
  - SD is the population standard deviation (ddof = 0), as printed in the paper.
  - Fail% = share of images with ImageReward < -1.
  - TIFA excludes images scored exactly 0.0 (scorer failures, see Sec. 2.6);
    TIFA deltas use the pairs where both images are valid.
  - Brief-level tests: brief score = mean of its two seeds; paired t-test over briefs,
    95% CI from the t distribution, Holm correction within the family named in each heading.

Usage:
    python evaluation/reproduce_paper_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev

from scipy.stats import t as t_dist
from scipy.stats import ttest_rel

SCORES = Path(__file__).resolve().parent / "scores"

CONFIGS = {
    "V1": {"M0": "m0_cfg65", "M1": "m1", "M2": "m2", "M3": "m3", "tifa": "tifa_rs1"},
    "V2": {"M0": "m0_v2_cfg65", "M1": "m1_v2", "M2": "m2_v2", "M3": "m3_v2", "tifa": "tifa_rs2"},
    "V3": {"M0": "m0_v3_cfg65", "M1": "m1_v3", "M2": "m2_v3", "M3": "m3_v3", "tifa": "tifa_rs3"},
}
TABLE3 = [("M2", "0.80", "m2_v2"), ("M2", "0.40", "m2_early04"),
          ("M3", "0.80", "m3_v2"), ("M3", "0.40", "m3_early04")]
TABLE3_V3 = [("M3", "0.80", "m3_v3"), ("M3", "0.60", "m3_v3_e06"), ("M3", "0.40", "m3_v3_e04")]
LOCAL_BRIEFS = {42, 43, 44, 46, 47, 48, 49, 50}  # rewritten between V2 and V3
COMMON42 = set(range(1, 51)) - LOCAL_BRIEFS
COND = {"M0": "M0_text_only", "M1": "M1_random", "M2": "M2_top1", "M3": "M3_topk"}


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
    print("\nTable 3. Effect of end_at with the IP-Adapter weight fixed at 0.3 "
          "(V2 prompts, Unsplash bank; V3 prompts, Pitt Ads bank)\n")
    print_row(["Config.", "Condition", "end_at", "CLIPScore", "Δ vs M0", "ImageReward", "Δ vs M0", "Fail%"])
    print_row(["---"] * 8)
    for version, rows in (("V2", TABLE3), ("V3", TABLE3_V3)):
        base = load(CONFIGS[version]["M0"])
        print_row([version, "M0", "-", *metric_columns(None, base)])
        for cond, end_at, stem in rows:
            print_row([version, cond, end_at, *metric_columns(base, load(stem))])


# ---------------------------------------------------------------------------
# Brief-level tests
# ---------------------------------------------------------------------------
def _brief_mean(pairs, briefs=None) -> dict[int, float]:
    acc: dict[int, list[float]] = {}
    for b, v in pairs:
        if v is not None and (briefs is None or b in briefs):
            acc.setdefault(b, []).append(v)
    return {b: mean(v) for b, v in acc.items()}


def brief(stem: str, metric: str, briefs=None) -> dict[int, float]:
    """metric: clip | ir (from <stem>_scores.json) or vqa | hps (stem = 'V3:M3_topk' style key)."""
    if metric in ("clip", "ir"):
        field = {"clip": "clipscore", "ir": "imagereward"}[metric]
        return _brief_mean(((r["brief_id"], r[field]) for r in load(stem)), briefs)
    version, cond = stem.split(":")
    field = {"vqa": "vqascore", "hps": "hpsv2"}[metric]
    rows = {}
    for fn in ("vqa_hps_scores.json", "vqa_hps_scores_g0g1.json"):
        rows.update(json.loads((SCORES / fn).read_text(encoding="utf-8")))
    return _brief_mean(((r["brief_id"], r.get(field)) for r in rows.values()
                        if r["version"] == version and r["condition"] == cond), briefs)


def paired_brief(a: dict, b: dict) -> dict:
    keys = sorted(a.keys() & b.keys())
    d = [a[k] - b[k] for k in keys]
    n, m = len(d), mean(d)
    sd = (sum((x - m) ** 2 for x in d) / (n - 1)) ** 0.5
    h = t_dist.ppf(0.975, n - 1) * sd / n ** 0.5
    p = ttest_rel([a[k] for k in keys], [b[k] for k in keys]).pvalue
    return {"n": n, "delta": m, "lo": m - h, "hi": m + h, "p": p}


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def print_tests(title: str, tests: list[tuple[str, dict]]) -> None:
    print(f"\n{title}\n")
    print_row(["Comparison", "n", "Δ [95% CI]", "p", "Holm p"])
    print_row(["---"] * 5)
    for (label, r), ph in zip(tests, holm([r["p"] for _, r in tests])):
        nd = 2 if "CLIPScore" in label else 3
        print_row([label, str(r["n"]), f"{r['delta']:+.{nd}f} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}]",
                   f"{r['p']:.3f}", f"{ph:.3f}"])


LABEL = {"clip": "CLIPScore", "ir": "ImageReward", "vqa": "VQAScore", "hps": "HPSv2"}


def end_at_tests() -> None:
    tests = []
    for cond, a, b in (("M2", "m2_early04", "m2_v2"), ("M3", "m3_early04", "m3_v2")):
        for metric in ("clip", "ir"):
            tests.append((f"V2 {cond} 0.4 vs 0.8, {LABEL[metric]}", paired_brief(brief(a, metric), brief(b, metric))))
    v3 = {"0.4": ("m3_v3_e04", "V3_e04:M3_topk"), "0.6": ("m3_v3_e06", "V3_e06:M3_topk"), "0.8": ("m3_v3", "V3:M3_topk")}
    for metric in ("clip", "ir", "vqa", "hps"):
        k = 0 if metric in ("clip", "ir") else 1
        for lvl in ("0.4", "0.6"):
            tests.append((f"V3 M3 {lvl} vs 0.8, {LABEL[metric]}",
                          paired_brief(brief(v3[lvl][k], metric), brief(v3["0.8"][k], metric))))
    print_tests("end_at, brief level (n = 50), Holm over these 12 comparisons (Sec. 3.2)", tests)
    m0 = {"clip": brief("m0_v3_cfg65", "clip")}
    print_tests("V3 M3 against M0, CLIPScore (Sec. 3.2 reports the unadjusted p)",
                [(f"V3 M3 end_at {lvl} vs M0, CLIPScore", paired_brief(brief(v3[lvl][0], "clip"), m0["clip"]))
                 for lvl in ("0.4", "0.6", "0.8")])


def weight_sweep() -> None:
    base = brief("m0_v3_cfg65", "clip")
    tests = [(f"V3 M3 weight {w} vs M0, CLIPScore", paired_brief(brief(stem, "clip"), base))
             for w, stem in (("0.30", "m3_v3"), ("0.25", "m3_w025"), ("0.20", "m3_w020"), ("0.10", "m3_w010"))]
    print_tests("IP-Adapter weight sweep, end_at 0.8, Holm over the four weights (Sec. 3.2)", tests)


def shared_seed() -> None:
    """V2 M1-M3 regenerated with the seed of M0 (variant `shared_seed`), 42 common briefs (Sec. 2.5)."""
    def src(kind, cond, metric):
        if metric in ("clip", "ir"):
            stem = {"g0": f"{cond.lower()}_v2_g0", "orig": CONFIGS["V2"][cond]}[kind]
        else:
            stem = {"g0": f"V2_g0:{COND[cond]}", "orig": f"V2:{COND[cond]}"}[kind]
        return brief(stem, metric, COMMON42)
    for title, fn in (("shared seed − M0", lambda c, m: paired_brief(src("g0", c, m), src("orig", "M0", m))),
                      ("separate seed − M0", lambda c, m: paired_brief(src("orig", c, m), src("orig", "M0", m))),
                      ("shared seed − separate seed", lambda c, m: paired_brief(src("g0", c, m), src("orig", c, m)))):
        tests = [(f"V2 {c}, {LABEL[m]}", fn(c, m)) for c in ("M1", "M2", "M3") for m in ("clip", "ir", "vqa", "hps")]
        print_tests(f"Seed policy, V2, 42 briefs: {title} (Holm over 12)", tests)


if __name__ == "__main__":
    table2()
    table3()
    end_at_tests()
    weight_sweep()
    shared_seed()
