#!/usr/bin/env python3
"""
================================================================================
VAI TRÒ TRONG PIPELINE RAG: Bước "soạn PROMPT — phiên bản V3 (seed chung)".
================================================================================

V3 khác V2 ở ĐÚNG MỘT chỗ: công thức seed.

  V1/V2: seed = base + brief_id*100 + CONDITIONS.index(condition)*10 + seed_index
         -> M0/M1/M2/M3 của CÙNG 1 brief nhận SEED KHÁC NHAU.
  V3   : seed = base + brief_id*100 + seed_index
         -> M0/M1/M2/M3 của CÙNG 1 brief nhận CHUNG 1 SEED.

Lý do sửa: nguyên tắc cô lập biến của thí nghiệm đòi hỏi giữa các điều kiện
M0-M3 CHỈ được khác nhau ở ảnh tham chiếu IP-Adapter (biến độc lập đang khảo
sát). Nếu seed cũng khác nhau, nhiễu ngẫu nhiên ban đầu của SDXL cũng khác,
làm nhiễu kết quả so sánh (không còn cô lập được đúng 1 biến). Bug này tồn
tại xuyên suốt V1 -> V2 -> V3 (ban đầu); V3 này sửa lại cho đúng.

V3 dùng lại prompt tích cực từ V2 (POSITIVE_PROMPTS_V2, đã sửa đúng cho 8
brief điện tử) và ảnh tham chiếu đã truy hồi ở outputs/retrieval_v3/ (không
đổi gì ở bước truy hồi, chỉ đổi seed).

Đầu vào : briefs.json + outputs/retrieval_v3/retrieval_results.json
Đầu ra  : outputs/prompts_v3.json (ghi đè bản cũ; bản cũ seed-khác-nhau được
          backup trước khi ghi đè bởi lệnh gọi script, không phải bởi chính
          script này)

Usage:
    python generation/prompt_builder_v3.py
    python generation/prompt_builder_v3.py --seeds-per-condition 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
from prompt_builder import (  # noqa: E402
    CONDITIONS,
    build_negative_prompt,
    group_references,
    load_json,
    reference_payload,
)
from prompt_builder_v2 import POSITIVE_PROMPTS_V2  # noqa: E402

BASE_DIR = Path(__file__).parent.parent
BRIEFS_JSON = BASE_DIR / "briefs.json"
RETRIEVAL_RESULTS_V3 = BASE_DIR / "outputs" / "retrieval_v3" / "retrieval_results.json"
PROMPTS_V3_JSON = BASE_DIR / "outputs" / "prompts_v3.json"


def output_path_v3(condition: str, brief_id: int, seed_index: int) -> str:
    return str(Path("outputs") / "generated_v3" / condition / f"brief_{brief_id:03d}_seed_{seed_index + 1}.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--briefs", type=Path, default=BRIEFS_JSON)
    parser.add_argument("--retrieval-results", type=Path, default=RETRIEVAL_RESULTS_V3)
    parser.add_argument("--output", type=Path, default=PROMPTS_V3_JSON)
    parser.add_argument("--seeds-per-condition", type=int, default=2)
    parser.add_argument("--base-seed", type=int, default=202600)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    args = parser.parse_args()

    if args.seeds_per_condition < 1:
        raise ValueError("--seeds-per-condition must be >= 1")

    briefs = load_json(args.briefs)
    retrieval_records = load_json(args.retrieval_results)
    references = group_references(retrieval_records)

    jobs = []
    for brief in briefs:
        brief_id = int(brief["id"])
        positive_prompt = POSITIVE_PROMPTS_V2.get(brief_id)
        if positive_prompt is None:
            raise KeyError(f"Thiếu POSITIVE_PROMPTS_V2 cho brief {brief_id}")

        for condition in CONDITIONS:
            refs = reference_payload(condition, brief_id, references)

            for seed_index in range(args.seeds_per_condition):
                # SEED CHUNG cho cả 4 điều kiện của cùng 1 brief -> cô lập đúng
                # biến ảnh tham chiếu (khác V1/V2 vốn seed lệch theo điều kiện).
                seed = args.base_seed + brief_id * 100 + seed_index
                jobs.append(
                    {
                        "brief_id": brief_id,
                        "brief_title": brief["title"],
                        "condition": condition,
                        "seed": seed,
                        "seed_index": seed_index + 1,
                        "width": args.width,
                        "height": args.height,
                        "positive_prompt": positive_prompt,
                        "negative_prompt": build_negative_prompt(brief),
                        "reference_paths": refs["reference_paths"],
                        "reference_records": refs["reference_records"],
                        "output_path": output_path_v3(condition, brief_id, seed_index),
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=2)

    print(f"Saved prompts/jobs: {args.output}")
    print(f"Jobs written: {len(jobs)}")
    print(f"Briefs: {len(briefs)}")
    print(f"Conditions: {len(CONDITIONS)}")


if __name__ == "__main__":
    main()
