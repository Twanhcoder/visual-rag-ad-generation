#!/usr/bin/env python3
"""
================================================================================
VAI TRÒ TRONG PIPELINE RAG: Bước "soạn PROMPT — phiên bản V2 (format Gemini)".
================================================================================

File này là NHÁNH SONG SONG của prompt_builder.py (V1). V1 KHÔNG bị đụng tới.

V2 khác V1 ở ĐÚNG MỘT chỗ: cách viết câu prompt tích cực (positive prompt).
  - V1: ghép nhiều "lớp" có nhãn ("Main subject: ... Composition: ...").
  - V2: mỗi brief là MỘT câu văn xuôi tiếng Anh viết theo FORMAT PROMPT TẠO ẢNH
        mà Google Gemini khuyến nghị (tài liệu image-generation prompt guide):
          * Ảnh sản phẩm: "A high-resolution, [ánh sáng] product photograph of
            [sản phẩm], [bối cảnh]. [Chi tiết ánh sáng]. [Góc máy + ống kính].
            [Bảng màu]. [Tông/tâm trạng]. Square 1:1."
          * Ảnh cảnh (dịch vụ): "A photorealistic [loại shot] of [chủ thể],
            [bối cảnh]. [Ánh sáng]. Shot from [góc] with [ống kính]. [Bảng màu].
            [Tâm trạng]. Square 1:1."
        Áp dụng nguyên tắc prompt của Gemini: rõ ràng & cụ thể, cấu trúc nhất
        quán, bám chặt thông tin brief (grounding), đưa chủ thể lên đầu.

QUAN TRỌNG — cách tạo prompt V2:
  50 prompt dưới đây do người soạn viết TAY (không gọi API, không LLM online),
  dịch & bám theo từng brief trong briefs.json. Vì thế V2 tái lập được y hệt V1:
  chỉ cần chạy lại file này là ra cùng prompts_v2.json.

NGUYÊN TẮC GIỮ NGUYÊN như V1 (để so sánh công bằng V1 vs V2):
  - Cùng seed formula, cùng negative prompt, cùng ảnh tham chiếu M0–M3.
  - Prompt dựng 1 lần/brief, tái dùng cho cả 4 điều kiện (cô lập biến ảnh tham chiếu).
  - Cùng công thức job -> run_pipeline.py đọc y như prompts.json của V1.
  - Chỉ khác: ảnh ra thư mục outputs/generated_v2/ (không đè ảnh V1).

Đầu vào : briefs.json + outputs/retrieval_results.json (từ batch_retrieve.py)
Đầu ra  : outputs/prompts_v2.json (danh sách job cho run_pipeline.py)

Usage:
    python generation/prompt_builder_v2.py
    python generation/prompt_builder_v2.py --seeds-per-condition 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# --- Tái dùng nguyên trạng các thành phần của V1 (KHÔNG sửa V1) ---
sys.path.insert(0, str(Path(__file__).parent))
from prompt_builder import (  # noqa: E402
    CONDITIONS,
    build_negative_prompt,
    group_references,
    load_json,
    reference_payload,
)


BASE_DIR = Path(__file__).parent.parent
BRIEFS_JSON = BASE_DIR / "briefs.json"
OUTPUT_DIR = BASE_DIR / "outputs"
RETRIEVAL_RESULTS = OUTPUT_DIR / "retrieval_results.json"
PROMPTS_V2_JSON = OUTPUT_DIR / "prompts_v2.json"


# ---------------------------------------------------------------------------
# 50 POSITIVE PROMPT V2 — viết tay theo format ảnh Gemini, tiếng Anh, bám brief.
# Mỗi câu: chủ thể (bám product) -> bối cảnh (context) -> ánh sáng -> góc máy/ống
# kính -> bảng màu (dịch từ colors của brief) -> tâm trạng (style) -> tỉ lệ.
# ---------------------------------------------------------------------------
POSITIVE_PROMPTS_V2 = {
    1: "A high-resolution, warm-lit product photograph of a 5kg ST25 Vietnamese rice bag with matte green-and-yellow retail packaging and a red label area, standing on a wooden family dinner table beside a bowl of steaming rice. Soft warm yellow lamp light with gentle steam rising. Front-facing eye-level shot with a 50mm lens, the packaging as the dominant subject. Straw yellow and earth brown color palette. Cozy family-storytelling mood. Square 1:1.",
    2: "A high-resolution, natural-light product photograph of a glass bottle of traditional Phu Quoc fish sauce with amber-brown liquid and a paper label, set before old wooden fermentation barrels at a coastal workshop. Warm late-afternoon sunset light. Front three-quarter shot with a 50mm lens. Amber brown and turmeric yellow color palette. Heritage analog-film craft mood. Square 1:1.",
    3: "A high-resolution, flash-lit product photograph of a crinkled retail pack of crispy bread sticks with a few sticks spilling out, on a dim dorm-room table during a late-night snack. Punchy direct flash lighting. Close front shot with a 35mm lens. Bright red and lemon-yellow color palette. Youthful energetic social-media mood. Square 1:1.",
    4: "A high-resolution, bright natural-light product photograph of an opened cardboard subscription box of fresh organic vegetables on a clean morning kitchen counter. Soft airy daylight from a window. Slightly top-down shot with a 50mm lens showing the produce clearly. Fresh green and milk-white color palette. Clean trustworthy wellness mood. Square 1:1.",
    5: "A high-resolution, moody product photograph of a premium fresh ramen meal kit beside a finished steaming ramen bowl on a small apartment kitchen counter at night. Warm practical kitchen light with rising steam. Front three-quarter shot with a 50mm lens. Ink black, vermilion red and white color palette. Premium urban Japanese-inspired mood. Square 1:1.",
    6: "A high-resolution, colorful product photograph of a matte pouch of baked purple sweet-potato chips beside a gym bag and yoga mat, chips scattered nearby. Bright clean daylight. Front shot with a 35mm lens. Lavender purple and pastel orange color palette. Energetic healthy-lifestyle mood. Square 1:1.",
    7: "A high-resolution, warm product photograph of a home-cooking beef pho sauce pack beside a steaming bowl of pho in a cozy home kitchen with faded family photos on the wall. Warm nostalgic light with soft steam. Front three-quarter shot with a 50mm lens. Warm brown and cream color palette. Emotional nostalgic home-kitchen mood. Square 1:1.",
    8: "A high-resolution, clean product photograph of a compact office rice-ball lunch pack on a tidy work desk beside a laptop and chopsticks during a short lunch break. Neutral daylight. Slightly top-down shot with a 50mm lens. Light blue and white color palette. Minimal modern practical mood. Square 1:1.",
    9: "A high-resolution, earthy product photograph of a kraft bag of whole-bean Dak Lak roasted coffee with beans spilling out, red coffee cherries and a farmer's hands in the misty background. Soft sunrise plantation light. Front shot with a 50mm lens. Dark brown and terracotta-orange color palette. Artisan documentary mood. Square 1:1.",
    10: "A high-resolution, pastel product photograph of an instant black-pearl milk tea kit beside a prepared bubble-tea cup with tapioca pearls on a cute study desk with wall stickers. Soft bright light. Front shot with a 35mm lens. Pastel pink and caramel brown color palette. Cute Korean pastel aesthetic. Square 1:1.",
    11: "A high-resolution, fresh product photograph of a natural coconut electrolyte drink bottle with condensation droplets and a sweat towel beside it, just after a morning run. Bright early sunlight. Front shot with a 50mm lens. Coconut teal and cool blue-white color palette. Clean performance sports mood. Square 1:1.",
    12: "A high-resolution, wellness product photograph of a 300ml bottle of cold-pressed vegetable juice with cold condensation on a bright office desk beside a planner and fresh vegetables. Soft natural morning light. Front shot with a 50mm lens. Avocado green, beetroot purple and carrot orange color palette. Elegant clean-beauty mood. Square 1:1.",
    13: "A high-resolution, nightlife product photograph of a local craft beer bottle and a filled glass with foam on a dark rooftop-bar table at night, friends blurred behind. Cool bar highlights with cold condensation. Front three-quarter shot with a 50mm lens. Black, brass gold and brick red color palette. Bold masculine local-pride mood. Square 1:1.",
    14: "A high-resolution, minimalist product photograph of an organic macadamia plant-milk carton beside a granola bowl on a clean breakfast table. Soft white daylight. Front shot with a 50mm lens. Cream white and pale green color palette. Minimal premium sustainable mood. Square 1:1.",
    15: "A high-resolution, cozy product photograph of a boxed herbal stress-relief tea set with a brewed cup in a dim reading corner, candlelight and a soft blanket, rain on the window. Warm low candlelight. Front three-quarter shot with a 50mm lens. Moss green and pale yellow color palette. Calm mindful spa-inspired mood. Square 1:1.",
    16: "A high-resolution, clean product photograph of a vitamin C 15% brightening serum bottle centered on a bright bathroom vanity in morning light beside skincare items. Soft natural sunlight from a mirror. Front eye-level shot with a 50mm lens. Turmeric yellow and pure white color palette. Clinical trustworthy aspirational beauty mood. Square 1:1.",
    17: "A high-resolution, bright product photograph of an SPF 50+ turmeric sunscreen tube resting on warm beach sand under tropical sunlight. Vivid direct sunlight. Front close shot with a 50mm lens. Buttery cream and coral orange color palette. Bright tropical dermatologist-backed mood. Square 1:1.",
    18: "A high-resolution, editorial flat-lay product photograph of a vegan matte tinted lip balm surrounded by dried flowers and green leaves in earthy tones. Soft diffused studio light. Top-down shot with a 50mm lens. Wine purple and earth brown color palette. Bold activist vegan-beauty mood. Square 1:1.",
    19: "A high-resolution, fresh product photograph of a herbal shampoo bottle with soapberry and ginger on a clean bathroom shelf, light rain outside and water droplets on wet hair nearby. Cool clean daylight. Front shot with a 50mm lens. Deep blue-green and wood brown color palette. Heritage-meets-modern-science mood. Square 1:1.",
    20: "A high-resolution, playful product photograph of a volcanic clay pore-cleansing mask jar on a bright bathroom counter with a smiling self-care selfie moment blurred behind. Fresh even light. Front shot with a 35mm lens. Charcoal gray and ocean blue color palette. Fun satisfying skincare social mood. Square 1:1.",
    21: "A high-resolution, poetic product photograph of a Vietnamese lotus perfume bottle at the edge of a lotus pond at sunrise, white silk fabric softly draped. Gentle golden morning light. Front three-quarter shot with an 85mm lens. Lotus pink and ivory white color palette. Luxury local editorial mood. Square 1:1.",
    22: "A high-resolution, gentle flat-lay product photograph of an alcohol-free Bulgarian rose toner bottle with cotton pads and a small round mirror in soft pink pastel tones. Soft even light. Top-down shot with a 50mm lens. Soft pink and cool blue-white color palette. Educational gentle pastel mood. Square 1:1.",
    23: "A high-resolution, cozy editorial product photograph of a minimalist unisex linen shirt laid on a small balcony in early morning with a coffee cup beside it. Soft warm morning daylight. Slightly top-down shot with a 50mm lens. Cream and moss green color palette. Slow-fashion cozy mood. Square 1:1.",
    24: "A high-resolution, luxury editorial photograph of a modern Vietnamese ao dai with brocade patterns displayed in an ancient courtyard, warm light and yellow chrysanthemums around. Warm golden light. Full-length front shot with an 85mm lens. Deep red and brass gold color palette. Luxury heritage magazine mood. Square 1:1.",
    25: "A high-resolution, street-documentary product photograph of a pair of recycled-fabric streetwear sneakers on a Hanoi walking street with confident urban styling. Natural overcast city light. Low front shot with a 35mm lens. Fresh green and industrial gray color palette. Edgy activist streetwear mood. Square 1:1.",
    26: "A high-resolution, analog-film product photograph of a canvas tote bag printed with old-town illustrations, held in a bustling old-quarter street scene. Warm nostalgic film light. Front shot with a 35mm lens. Straw yellow and black color palette. Artsy illustrative local-culture mood. Square 1:1.",
    27: "A high-resolution, vibrant editorial photograph of a UV-protective bikini swimwear set on a sunny beach with splashing white waves. Bright sunny daylight. Front shot with a 50mm lens. Sunny yellow, turquoise and lotus pink color palette. Body-positive summer mood. Square 1:1.",
    28: "A high-resolution, minimalist product photograph of a handcrafted agarwood wooden watch on an artisan workbench, a craftsman's hands carving in the warm-lit workshop behind. Warm focused workshop light. Close front shot with an 85mm lens. Wood brown and platinum gold color palette. Artisan luxury slow-craft mood. Square 1:1.",
    29: "A photorealistic wide-angle scene of a two-day Sa Pa farm experience, a family harvesting vegetables on green terraced rice fields with misty hills. Soft misty morning light. Wide establishing shot with a 24mm lens. Deep green and straw yellow color palette. Wholesome family educational-adventure mood. Square 1:1.",
    30: "A photorealistic wide scene of a sustainable waterfront homestay on the Thu Bon river in Hoi An at festival night, glowing lanterns reflected on the water. Warm lantern glow reflecting on the river. Wide establishing shot with a 35mm lens. Lantern yellow and red color palette. Romantic slow-travel editorial mood. Square 1:1.",
    31: "A photorealistic scene of a North-South train journey viewed through the carriage window as green rice fields rush past. Soft natural daylight. Over-the-shoulder shot with a 35mm lens. Blue and sunset orange color palette. Cinematic solo-adventure wanderlust mood. Square 1:1.",
    32: "A photorealistic wide scene of a luxury Da Nang golf course at early morning with light mist and the ocean in the distance. Soft prestige morning light. Wide establishing shot with a 24mm lens. Golf green and silver white color palette. Prestige luxury resort mood. Square 1:1.",
    33: "A photorealistic scene inside a vast Phong Nha cave with jungle sunbeams filtering down onto explorers below. Dramatic shafts of light in deep shadow. Wide low-angle shot with a 16mm lens. Cave turquoise and deep black color palette. Epic photography-first discovery mood. Square 1:1.",
    34: "A photorealistic scene of a Da Lat meditation retreat, a person in a warm sweater walking through a misty pine forest at dawn with visible breath. Cool soft dawn mist. Wide shot with a 35mm lens. Forest green and mist white color palette. Mindful poetic misty mood. Square 1:1.",
    35: "A photorealistic scene of a happy student holding a foreign university acceptance letter at a study desk with tears of joy. Warm hopeful daylight. Medium shot with a 50mm lens. Academic navy blue and victory gold color palette. Aspirational achievement mood. Square 1:1.",
    36: "A photorealistic scene of a child coding on a laptop with a colorful code screen, smiling in focus. Bright playful light. Medium shot with a 50mm lens. Technical purple and youthful blue color palette. Future-forward playful educational mood. Square 1:1.",
    37: "A photorealistic scene of a freelance content creator working on a laptop with many tabs open in a bright coffee shop with a free-working vibe. Warm cafe daylight. Medium shot with a 35mm lens. Deep orange, black and white color palette. Empowering grounded creator mood. Square 1:1.",
    38: "A high-resolution product photograph of a personal-finance mindset book on a tidy desk beside a planner and neon highlighters. Clean natural daylight. Slightly top-down shot with a 50mm lens. Brass gold and navy blue color palette. Relatable data-driven desk mood. Square 1:1.",
    39: "A photorealistic scene of an adult beginner painting class in a warm cozy studio, adults laughing at easels with palettes full of color. Warm inviting light. Wide shot with a 35mm lens. Warm yellow and peppermint green color palette. Inclusive anti-perfectionist workshop mood. Square 1:1.",
    40: "A photorealistic scene of a beginner stock-investing lesson, a green trading chart on a laptop screen beside a coffee cup in morning light. Bright morning light. Medium shot with a 50mm lens. Financial blue and growth green color palette. Confident educational data-driven mood. Square 1:1.",
    41: "A photorealistic scene of a lively soft-skills workshop for final-year students with a flip chart and an engaged mentor. Bright professional light. Wide shot with a 35mm lens. Professional blue and energetic orange color palette. Empowering mentorship mood. Square 1:1.",
    42: "A high-resolution, vibrant product photograph of a smartphone with a colorful custom-printed phone case standing upright on a sticker-covered desk beside an open laptop, soft neon lights glowing nearby. Soft pink and purple neon accent lighting. Front three-quarter shot with a 50mm lens. Neon pink and electric purple color palette. Playful Gen-Z personalization mood. Square 1:1.",
    43: "A high-resolution, clean product photograph of a pair of wireless noise-cancelling earbuds with their charging case open on a dorm-room study desk beside textbooks and a laptop, soft daylight from a library window. Soft neutral daylight. Front close shot with a 50mm lens. Charcoal black, white and mint teal color palette. Clean budget-tech student mood. Square 1:1.",
    44: "A high-resolution, minimal product photograph of a compact 20000mAh fast-charging power bank resting beside an open work bag at an airport gate, a smartphone charging cable connected. Clean neutral daylight. Front three-quarter shot with a 50mm lens. Silver gray and matte black color palette. Reliable minimal professional-travel mood. Square 1:1.",
    45: "A high-resolution product photograph of a bag of light-roast Cau Dat Arabica coffee on a workbench, a misty Cau Dat coffee hill and a roasting drum behind. Soft highland mist light. Front shot with a 50mm lens. Highland green and roasted-coffee brown color palette. Terroir specialty-artisan mood. Square 1:1.",
    46: "A high-resolution, clean product photograph of a smart touch-control LED desk lamp glowing softly over a tidy study desk with neatly stacked books in the evening. Soft warm-white lamp light with a gentle blue accent glow. Front three-quarter shot with a 50mm lens. Warm white and light sky blue color palette. Trustworthy family-tech evening-study mood. Square 1:1.",
    47: "A high-resolution, rugged product photograph of a mini waterproof bluetooth speaker clipped to a hiking backpack strap on a mountain camping trail, water droplets visible on its casing. Bright outdoor daylight. Front close shot with a 35mm lens. Energetic orange and matte black color palette. Rugged outdoor-adventure youth mood. Square 1:1.",
    48: "A high-resolution, vibrant product photograph of a budget mechanical gaming keyboard glowing with colorful RGB backlighting on a small gaming desk, a bright monitor screen blurred behind. Dynamic RGB ambient lighting. Front close shot with a 35mm lens. Matte black and multicolor RGB color palette. Energetic student-gamer mood. Square 1:1.",
    49: "A high-resolution, practical product photograph of a phone livestream clamp stand holding a smartphone at a home livestream selling corner, a ring light glowing beside neatly arranged products. Soft ring-light glow. Front three-quarter shot with a 50mm lens. Black and white color palette. Practical creator-economy mood. Square 1:1.",
    50: "A high-resolution, energetic product photograph of an affordable smart health watch worn on a wrist mid-stride during a morning jog, its screen clearly displaying a heart-rate reading. Bright crisp morning sunlight. Close front three-quarter shot with a 50mm lens. Matte black and health green color palette. Accessible health-conscious active mood. Square 1:1.",
}


def build_positive_prompt_v2(brief: dict[str, Any]) -> str:
    """Lấy prompt V2 viết tay theo brief_id. Lỗi nếu thiếu (không nên xảy ra)."""
    brief_id = int(brief["id"])
    prompt = POSITIVE_PROMPTS_V2.get(brief_id)
    if prompt is None:
        raise KeyError(f"Thiếu POSITIVE_PROMPTS_V2 cho brief {brief_id}")
    return prompt


def output_path_v2(condition: str, brief_id: int, seed_index: int, generated_dir: str = "generated_v2") -> str:
    """Ảnh V2 lưu tách riêng trong outputs/<generated_dir>/ để không đè ảnh của lần chạy khác."""
    return str(Path("outputs") / generated_dir / condition / f"brief_{brief_id:03d}_seed_{seed_index + 1}.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--briefs", type=Path, default=BRIEFS_JSON)
    parser.add_argument("--retrieval-results", type=Path, default=RETRIEVAL_RESULTS)
    parser.add_argument("--output", type=Path, default=PROMPTS_V2_JSON)
    parser.add_argument("--seeds-per-condition", type=int, default=2)
    parser.add_argument("--base-seed", type=int, default=202600)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--generated-dir", default="generated_v2", help="Tên thư mục con trong outputs/ để lưu ảnh (mặc định generated_v2)")
    args = parser.parse_args()

    if args.seeds_per_condition < 1:
        raise ValueError("--seeds-per-condition must be >= 1")

    briefs = load_json(args.briefs)
    retrieval_records = load_json(args.retrieval_results)
    references = group_references(retrieval_records)

    jobs = []
    # Ma trận job GIỐNG HỆT V1: 50 brief × 4 điều kiện × N seed. Chỉ khác positive_prompt
    # (format Gemini, tiếng Anh) và output_path (generated_v2/).
    for brief in briefs:
        brief_id = int(brief["id"])
        # Prompt dựng 1 lần/brief rồi tái dùng cho cả 4 điều kiện (cô lập biến ảnh tham chiếu).
        positive_prompt = build_positive_prompt_v2(brief)

        for condition in CONDITIONS:
            refs = reference_payload(condition, brief_id, references)

            for seed_index in range(args.seeds_per_condition):
                # SEED FORMULA GIỐNG HỆT V1 -> ảnh V2 và V1 cùng seed để so sánh cặp.
                seed = args.base_seed + brief_id * 100 + CONDITIONS.index(condition) * 10 + seed_index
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
                        "negative_prompt": build_negative_prompt(brief),  # dùng lại negative V1
                        "reference_paths": refs["reference_paths"],
                        "reference_records": refs["reference_records"],
                        "output_path": output_path_v2(condition, brief_id, seed_index, args.generated_dir),
                        "prompt_version": "v2",  # metadata; run_pipeline.py bỏ qua khoá thừa
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=2)

    print(f"Saved prompts/jobs (V2): {args.output}")
    print(f"Jobs written: {len(jobs)}")
    print(f"Briefs: {len(briefs)}")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Seeds per condition: {args.seeds_per_condition}")


if __name__ == "__main__":
    main()
