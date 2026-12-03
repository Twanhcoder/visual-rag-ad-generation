#!/usr/bin/env python3
"""
================================================================================
VAI TRÒ TRONG PIPELINE RAG: Bước "soạn PROMPT" — chuẩn bị đề bài cho máy sinh ảnh.
================================================================================

File này dựng câu lệnh văn bản (prompt) và danh sách "job" (việc cần sinh) cho
mô hình SDXL. Mỗi job mô tả: sinh ảnh nào, prompt gì, seed bao nhiêu, dùng ảnh
tham chiếu nào.

NGUYÊN TẮC THÍ NGHIỆM QUAN TRỌNG NHẤT:
  Cùng MỘT prompt văn bản được dùng lại cho cả 4 nhóm M0, M1, M2, M3.
  Nhờ vậy, khác biệt kết quả CHỈ đến từ "chiến lược ảnh tham chiếu", chứ không
  phải do câu chữ prompt khác nhau -> đây chính là cách "cô lập biến" để so sánh
  công bằng (M0 = không ảnh tham chiếu; M1/M2/M3 = các cách chọn ảnh khác nhau).

Đầu vào : briefs.json + outputs/retrieval_results.json (từ batch_retrieve.py)
Đầu ra  : outputs/prompts.json (danh sách job cho run_pipeline.py thực thi)

Cách dựng prompt: ghép nhiều "lớp" mô tả (sản phẩm, bố cục, chất liệu, phong
cách, màu...) thành 1 câu tiếng Anh dài, vì SDXL hiểu tiếng Anh tốt nhất.

Usage:
    python generation/prompt_builder.py
    python generation/prompt_builder.py --seeds-per-condition 1
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).parent.parent
BRIEFS_JSON = BASE_DIR / "briefs.json"
OUTPUT_DIR = BASE_DIR / "outputs"
RETRIEVAL_RESULTS = OUTPUT_DIR / "retrieval_results.json"
PROMPTS_JSON = OUTPUT_DIR / "prompts.json"

# 4 nhóm điều kiện của thí nghiệm (đây là biến độc lập cần so sánh):
#   M0 = chỉ dùng prompt text, KHÔNG ảnh tham chiếu (baseline thuần SDXL)
#   M1 = prompt + ảnh tham chiếu ngẫu nhiên
#   M2 = prompt + ảnh tham chiếu top-1 (giống nhất)
#   M3 = prompt + nhiều ảnh tham chiếu top-k đa dạng
CONDITIONS = [
    "M0_text_only",
    "M1_random",
    "M2_top1",
    "M3_topk",
]

# NEGATIVE PROMPT = mô tả những thứ KHÔNG muốn có trong ảnh (lỗi tay, mờ, watermark,
# chữ sai chính tả, trông như đồ nhựa/3D...). SDXL sẽ cố tránh các đặc điểm này.
NEGATIVE_PROMPT = (
    "low quality, blurry, distorted objects, deformed hands, extra fingers, "
    "bad anatomy, unreadable text, watermark, logo artifacts, misspelled text, "
    "cropped product, duplicate product, cluttered composition, harsh shadows, "
    "overexposed, underexposed, unrealistic packaging, 3d render, CGI, plastic toy look, "
    "overly glossy surface, artificial studio render, floating product"
)

# Các brief thuộc nhóm DỊCH VỤ/TRẢI NGHIỆM (du lịch 29-34, khoá học 35-37 & 39-41).
# Nhóm này cần prompt mô tả "khung cảnh trải nghiệm" thay vì "bao bì sản phẩm".
# Lưu ý brief 38 là quyển sách (sản phẩm vật lý) nên KHÔNG nằm trong nhóm dịch vụ.
SERVICE_BRIEF_IDS = {29, 30, 31, 32, 33, 34, 35, 36, 37, 39, 40, 41}

NEGATIVE_PROMPT_BY_BRIEF = {
    1: (
        "perfume bottle, cosmetic bottle, skincare product, medicine bottle, "
        "luxury fragrance packaging, brown premium pouch, black luxury box, "
        "restaurant rice bowl as the main subject instead of packaged rice, "
        "metallic gold package, glass bottle, hard box packaging, smooth luxury pouch"
    ),
}

# Dưới đây là các "thư viện lớp mô tả" — mỗi dict map brief_id -> 1 mảnh mô tả tiếng Anh.
# build_positive_prompt() sẽ ghép các lớp này lại. Tách riêng từng lớp giúp dễ tinh chỉnh
# độc lập (đổi màu không ảnh hưởng bố cục, đổi phong cách không ảnh hưởng chất liệu...).

# Lớp 1 — SẢN PHẨM: chủ thể chính của ảnh là gì.
PRODUCT_PROMPTS = {
    1: "a 5kg ST25 Vietnamese rice bag, plastic retail packaging, bright green and yellow bag, red Vietnamese-style label area, large rice-grain window or rice bowl graphic on the front",
    2: "a glass bottle of traditional Phu Quoc fish sauce",
    3: "a packaged crispy breadstick snack",
    4: "a subscription box of fresh organic vegetables",
    5: "a premium fresh ramen meal kit",
    6: "a bag of baked purple sweet potato chips",
    7: "a home-cooking beef pho sauce package",
    8: "a compact office rice ball lunch pack",
    9: "a bag of whole-bean Dak Lak roasted coffee",
    10: "an instant black pearl milk tea kit",
    11: "a natural coconut electrolyte drink bottle",
    12: "a 300ml bottled cold-pressed vegetable juice",
    13: "a local craft beer with robusta coffee flavor",
    14: "an organic macadamia plant milk carton",
    15: "a boxed herbal stress-relief tea set",
    16: "a vitamin C brightening serum bottle",
    17: "an SPF 50+ turmeric sunscreen tube",
    18: "a vegan matte tinted lip balm",
    19: "a herbal shampoo bottle with soapberry and ginger",
    20: "a volcanic clay pore-cleansing mask jar",
    21: "a Vietnamese lotus perfume bottle",
    22: "an alcohol-free Bulgarian rose toner bottle",
    23: "a minimalist unisex linen shirt",
    24: "a modern Vietnamese ao dai with brocade patterns",
    25: "a pair of recycled fabric streetwear sneakers",
    26: "a canvas tote bag with old town illustration",
    27: "a UV-protective stretch bikini swimwear set",
    28: "a handcrafted wooden watch made from agarwood",
    29: "a two-day Sapa farm experience tour",
    30: "a sustainable waterfront homestay in Hoi An",
    31: "a North-South train travel pass with five stops",
    32: "a luxury four-day Da Nang golf travel package",
    33: "a three-day Phong Nha nature photography tour",
    34: "a five-day Da Lat meditation retreat",
    35: "an online IELTS course advertising visual",
    36: "a children's Python coding learning app",
    37: "a freelance content marketing online course",
    38: "a personal finance mindset book for people in their twenties",
    39: "an adult beginner-friendly painting class",
    40: "a 30-day beginner stock investing course",
    41: "a soft-skills training program for final-year students",
    42: "a handcrafted Van Phuc silk scarf",
    43: "a jar of pure U Minh Ha forest honey",
    44: "a hand-engraved Bat Trang ceramic tea set",
    45: "a bag of light-roast Cau Dat Arabica coffee",
    46: "a Tet gift box of Tay Ninh shrimp salt",
    47: "a Hue conical hat with royal embroidery",
    48: "an organic Phu Quoc black pepper grinder",
    49: "a large Binh Duong lacquer painting for interiors",
    50: "a Tay Nguyen rice wine gift bottle",
}

# Lớp 2 — BỐ CỤC: sắp đặt chủ thể trong khung hình thế nào (góc chụp, vật phụ trợ, nền).
COMPOSITION_PROMPTS = {
    1: "front-facing retail packshot, one main rice bag centered, several similar rice bags stacked behind it like a supermarket product display, visible white rice grains near the package, simple commercial shelf-style composition",
    2: "front-facing bottle packshot with wooden fish-sauce barrels and coastal craft details in the background",
    3: "packaged snack bag in the foreground, crisp bread sticks visible, casual late-night dorm room table",
    4: "fresh vegetable subscription box opened on a bright kitchen counter, produce clearly visible",
    5: "ramen meal kit and finished ramen bowl on a small apartment kitchen counter at night",
    6: "snack package beside a gym bag and yoga mat, chips visible in a clean lifestyle setup",
    7: "sauce package beside a steaming bowl of beef pho in a warm home kitchen",
    8: "compact rice ball lunch pack on an office desk beside laptop and utensils",
    9: "whole-bean coffee bag in foreground with coffee cherries and farmer hands in background",
    10: "instant milk tea kit and prepared bubble tea cup on a cute study desk",
    11: "coconut electrolyte drink bottle after a morning workout, sweat towel and sunlight",
    12: "cold-pressed juice bottle on a bright office desk with planner and fresh vegetables",
    13: "craft beer bottle or can and filled glass on a rooftop bar table at night",
    14: "plant milk carton beside granola bowl on a clean breakfast table",
    15: "herbal tea box and brewed cup in a cozy reading corner with candlelight",
}

# Lớp 3 — CHẤT LIỆU/BỀ MẶT: vật liệu bao bì, kết cấu (nhựa mờ, thuỷ tinh, giấy kraft...).
MATERIAL_PROMPTS = {
    1: "matte flexible plastic rice bag, soft crinkled packaging, sealed top edge, pillow-bag structure, printed retail label blocks, slight wrinkles and folds, real supermarket consumer-goods packaging",
    2: "clear glass bottle, amber brown liquid, paper label, wooden cork or cap, subtle glass reflections",
    3: "crinkled snack pack film, visible crispy bread sticks, bright printed packaging, casual handheld snack texture",
    4: "corrugated cardboard produce box, fresh leafy vegetables, natural moisture, clean kitchen surfaces",
    5: "fresh noodle kit packaging, glossy ramen bowl, steam, ceramic bowl, realistic broth surface",
    6: "matte snack pouch, baked chip texture, gym fabric, yoga mat rubber texture",
    7: "sauce pouch or jar packaging, steaming soup, glossy broth, ceramic bowl, kitchen steam",
    8: "compact food wrapper, rice grain texture, office desk laminate, practical lunch packaging",
    9: "kraft coffee bag, roasted bean texture, matte label, earthy burlap or farm texture",
    10: "pastel sachet packaging, translucent bubble tea cup, tapioca pearls, desk stationery texture",
    11: "clear plastic drink bottle, condensation droplets, sports towel fabric, morning sunlight",
    12: "clear juice bottle, cold condensation, fresh vegetable texture, clean paper planner",
    13: "aluminum can or glass beer bottle, cold condensation, foam in glass, dark bar surface",
    14: "paper carton packaging, breakfast ceramic bowl, granola texture, clean table surface",
    15: "paper tea box, tea sachets, ceramic cup, candle wax, soft blanket fabric",
}

# Lớp 4 — KIỂU ẢNH: chất ảnh tổng thể (ảnh chụp thật, ánh sáng tự nhiên, không phải render 3D).
IMAGE_TEXTURE_PROMPTS = {
    1: "real product photography, handheld retail-store realism, natural shadows, practical shelf lighting, slight packaging imperfections, not a luxury render",
    2: "warm documentary product photography, analog color, real workshop texture",
    3: "social media snack photography, energetic but realistic flash-lit texture",
    4: "bright clean natural-light photography, fresh produce realism",
    5: "urban food photography, steam and warm practical kitchen lighting",
    6: "fitness lifestyle product photo, crisp fabric and snack textures",
    7: "nostalgic home-food photography, steam and warm shadows",
    8: "minimal practical office product photography, clean daylight",
    9: "earthy documentary coffee photography, natural grain and farm texture",
    10: "soft pastel social content photography, cute but realistic desk lighting",
    11: "sports drink photography, real sweat and condensation texture",
    12: "wellness product photography, fresh condensation and natural light",
    13: "nightlife product photography, cold drink condensation and bar highlights",
    14: "sustainable breakfast product photography, soft daylight and paper carton texture",
    15: "cozy tea product photography, low warm light and tactile fabric texture",
}

# Lớp 5 — PHONG CÁCH: tông cảm xúc/thẩm mỹ thương hiệu (ấm áp gia đình, sang trọng, năng động...).
STYLE_PROMPTS = {
    1: "warm family storytelling, cozy domestic photography",
    2: "heritage craft documentary, warm analog film look",
    3: "youthful colorful social snack photography",
    4: "bright clean trustworthy wellness photography",
    5: "premium casual urban Japanese-inspired food photography",
    6: "energetic colorful fitness lifestyle photography",
    7: "nostalgic emotional home-kitchen photography",
    8: "minimal clean modern product lifestyle photography",
    9: "earthy artisan documentary coffee photography",
    10: "cute Korean pastel desk aesthetic",
    11: "clean performance sports lifestyle photography",
    12: "elegant wellness clean-beauty photography",
    13: "bold masculine local-pride nightlife photography",
    14: "minimalist premium sustainable lifestyle photography",
    15: "calm mindful spa-inspired cozy photography",
    16: "clinical trust with aspirational skincare photography",
    17: "bright tropical dermatologist-backed beauty photography",
    18: "bold activist vegan beauty editorial",
    19: "heritage meets modern science beauty photography",
    20: "fun satisfying skincare social content look",
    21: "luxury local poetic editorial perfume photography",
    22: "gentle educational pastel skincare photography",
    23: "slow-fashion cozy editorial photography",
    24: "luxury heritage fashion magazine editorial",
    25: "edgy activist street documentary photography",
    26: "artsy illustrative local-culture lifestyle photography",
    27: "body-positive vibrant summer editorial photography",
    28: "artisan luxury slow-craft minimalist photography",
    29: "wholesome family educational adventure photography",
    30: "romantic editorial slow-travel warm film tone",
    31: "cinematic solo-adventure wanderlust photography",
    32: "prestige luxury resort photography",
    33: "epic photography-first adventure discovery visual",
    34: "misty mindful poetic retreat photography",
    35: "aspirational academic achievement photography",
    36: "future-forward playful educational technology visual",
    37: "empowering grounded community-based creator visual",
    38: "relatable data-driven desk lifestyle photography",
    39: "warm inclusive anti-perfectionist workshop photography",
    40: "confident educational financial technology visual",
    41: "professional youthful mentorship workshop photography",
    42: "heritage luxury slow-craft editorial photography",
    43: "pure nature documentary wild authenticity",
    44: "zen artisan calm pottery editorial photography",
    45: "terroir storytelling specialty coffee artisan photography",
    46: "festive nostalgic Vietnamese Tet cultural photography",
    47: "cultural-pride artisanal heritage editorial photography",
    48: "gourmet sensory culinary editorial photography",
    49: "luxury heritage interior editorial photography",
    50: "bold ethnic-art cultural celebration photography",
}

# Lớp 6 — MÀU SẮC: từ điển dịch tên màu TIẾNG VIỆT (trong brief) sang TIẾNG ANH (cho SDXL).
# Brief ghi màu kiểu "Vàng rơm", nhưng SDXL cần "straw yellow" mới hiểu đúng.
COLOR_TERMS = {
    "Vàng rơm": "straw yellow",
    "Nâu đất": "earth brown",
    "Nâu hổ phách": "amber brown",
    "Vàng nghệ": "turmeric yellow",
    "Đỏ tươi": "bright red",
    "Vàng chanh": "lemon yellow",
    "Xanh lá": "fresh green",
    "Trắng sữa": "milk white",
    "Đen mực": "ink black",
    "Đỏ son": "vermilion red",
    "Trắng": "white",
    "Tím lavender": "lavender purple",
    "Cam pastel": "pastel orange",
    "Nâu ấm": "warm brown",
    "Kem": "cream",
    "Xanh dương nhạt": "light blue",
    "Nâu đậm": "dark brown",
    "Cam đất": "terracotta orange",
    "Hồng pastel": "pastel pink",
    "Nâu caramel": "caramel brown",
    "Xanh dừa": "coconut teal",
    "Trắng xanh": "cool blue-white",
    "Xanh bơ": "avocado green",
    "Tím củ dền": "beetroot purple",
    "Cam cà rốt": "carrot orange",
    "Đen": "black",
    "Vàng đồng": "brass gold",
    "Đỏ gạch": "brick red",
    "Kem trắng": "cream white",
    "Xanh lá nhạt": "pale green",
    "Xanh rêu": "moss green",
    "Vàng nhạt": "pale yellow",
    "Vàng nghệ": "turmeric yellow",
    "Trắng tinh": "pure white",
    "Vàng kem": "buttery cream yellow",
    "Cam san hô": "coral orange",
    "Đỏ nho": "wine purple",
    "Xanh đen": "deep blue-green",
    "Nâu gỗ": "wood brown",
    "Xám than": "charcoal gray",
    "Xanh nước biển": "ocean blue",
    "Hồng sen": "lotus pink",
    "Trắng ngà": "ivory white",
    "Hồng nhạt": "soft pink",
    "Xanh trắng": "blue-white",
    "Xám công nghiệp": "industrial gray",
    "Vàng nắng": "sunny yellow",
    "Xanh ngọc": "turquoise",
    "Vàng bạch kim": "platinum gold",
    "Xanh lá đậm": "deep green",
    "Vàng đèn lồng": "lantern yellow",
    "Xanh dương": "blue",
    "Cam hoàng hôn": "sunset orange",
    "Xanh golf": "golf green",
    "Trắng bạc": "silver white",
    "Xanh ngọc hang": "cave turquoise",
    "Đen sâu": "deep black",
    "Xanh rừng": "forest green",
    "Trắng sương": "mist white",
    "Xanh dương học thuật": "academic navy blue",
    "Vàng chiến thắng": "victory gold",
    "Tím kỹ thuật": "technical purple",
    "Xanh dương trẻ": "youthful blue",
    "Cam đậm": "deep orange",
    "Xanh navy": "navy blue",
    "Vàng ấm": "warm yellow",
    "Xanh peppermint": "peppermint green",
    "Xanh tài chính": "financial blue",
    "Vàng tăng trưởng": "growth green",
    "Xanh chuyên nghiệp": "professional blue",
    "Cam nhiệt huyết": "energetic orange",
    "Vàng tơ": "silk gold",
    "Vàng mật ong": "honey gold",
    "Xanh tràm": "melaleuca green",
    "Nâu đất": "clay brown",
    "Xanh ngọc gốm": "ceramic teal",
    "Xanh cao nguyên": "highland green",
    "Nâu rang": "roasted coffee brown",
    "Đỏ Tết": "Tet red",
    "Vàng": "golden yellow",
    "Tím Huế": "Hue purple",
    "Đen tiêu": "pepper black",
    "Xanh đảo": "island blue",
    "Đen mài": "lacquer black",
    "Vàng lá": "gold leaf",
    "Đỏ thổ cẩm": "brocade red",
}


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def translate_colors(colors: str) -> str:
    """Chuyển chuỗi màu tiếng Việt của brief -> chuỗi màu tiếng Anh để nhét vào prompt."""
    translated = []
    for part in colors.split(","):
        # Bỏ mã hex (vd "#FFCC00") nếu có, chỉ giữ lại tên màu để tra từ điển.
        name = re.sub(r"#[0-9A-Fa-f]{3,8}", "", part).strip()
        if not name:
            continue
        # Có trong từ điển thì dịch, không có thì giữ nguyên (fallback an toàn).
        translated.append(COLOR_TERMS.get(name, name))
    return ", ".join(translated)


def build_positive_prompt(brief: dict[str, Any]) -> str:
    """
    Ghép 6 lớp mô tả thành 1 prompt "tích cực" (mô tả thứ MUỐN có) cho 1 brief.
    Có 2 nhánh: brief DỊCH VỤ tả "khung cảnh trải nghiệm", brief SẢN PHẨM tả "bao bì".
    Nếu brief không có sẵn mô tả riêng -> dùng giá trị mặc định (fallback) cho an toàn.
    """
    brief_id = int(brief["id"])
    product = PRODUCT_PROMPTS.get(brief_id, brief["search_query"])
    if brief_id in SERVICE_BRIEF_IDS:
        composition_fallback = (
            f"scene-first travel and service advertising composition, "
            f"clearly showing {product} within this visual scene: {brief['search_query']}"
        )
    else:
        composition_fallback = (
            f"product-first commercial composition based on this visual scene: {brief['search_query']}"
        )
    composition = COMPOSITION_PROMPTS.get(brief_id, composition_fallback)
    style = STYLE_PROMPTS.get(brief_id, "professional commercial photography")
    material = MATERIAL_PROMPTS.get(brief_id, "realistic product materials, tactile surfaces, natural imperfections")
    image_texture = IMAGE_TEXTURE_PROMPTS.get(
        brief_id,
        "real commercial photography, natural shadows, believable product texture, not a 3d render",
    )
    colors = translate_colors(brief.get("colors", ""))

    if brief_id in SERVICE_BRIEF_IDS:
        subject_rule = (
            "The advertised place, experience or service must be the clearest "
            "focal point of the image, shown as a wide establishing scene."
        )
        closing = (
            "Real commercial advertising photography, believable real-world scene, clean lighting, "
            "sharp focus, usable social advertising image. No readable text overlay, no random brand names."
        )
    else:
        subject_rule = "The product packaging must be the largest and clearest object in the image."
        closing = (
            "Real commercial product photography, believable packaging shape, clean lighting, "
            "sharp focus, usable social advertising image. Use label-like graphic blocks only, "
            "no readable text overlay, no random brand names."
        )

    # Lắp các lớp lại thành prompt cuối cùng, đặt nhãn rõ ràng (Main subject / Composition / ...)
    # để SDXL phân tích đúng vai trò từng phần.
    return (
        f"Main subject: {product}. "
        f"{subject_rule} "
        f"Composition: {composition}. "
        f"Material and surface detail: {material}. "
        f"Background mood: {brief['search_query']}. "
        f"Visual style: {style}. "
        f"Image texture: {image_texture}. "
        f"Dominant color palette: {colors}. "
        f"{closing}"
    )


def build_negative_prompt(brief: dict[str, Any]) -> str:
    """Negative prompt = mặc định chung + phần bổ sung riêng cho vài brief dễ bị nhầm sản phẩm."""
    brief_id = int(brief["id"])
    extra = NEGATIVE_PROMPT_BY_BRIEF.get(brief_id)
    if not extra:
        return NEGATIVE_PROMPT  # đa số brief chỉ cần negative prompt chung
    return f"{NEGATIVE_PROMPT}, {extra}"  # vd brief 1: thêm "đừng vẽ thành chai nước hoa/mỹ phẩm"


def group_references(records: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """
    Gom danh sách phẳng retrieval_results.json thành cấu trúc tra theo brief_id:
        { brief_id: { "M1_random": rec, "M2_top1": rec, "M3_topk": [rec, rec, ...] } }
    Mục đích: lát nữa cần ảnh tham chiếu cho 1 brief + 1 điều kiện là lấy ngay được.
    """
    grouped: dict[int, dict[str, Any]] = {}

    for record in records:
        brief_id = int(record["brief_id"])
        grouped.setdefault(brief_id, {"M1_random": None, "M2_top1": None, "M3_topk": []})

        condition = record["condition"]
        if condition == "M1_random":
            grouped[brief_id]["M1_random"] = record
        elif condition == "M2_top1":
            grouped[brief_id]["M2_top1"] = record
        elif condition.startswith("M3_topk_"):
            grouped[brief_id]["M3_topk"].append(record)

    for refs in grouped.values():
        refs["M3_topk"].sort(key=lambda item: item["condition"])

    return grouped


def reference_payload(condition: str, brief_id: int, references: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Trả về ảnh tham chiếu tương ứng cho 1 (điều kiện, brief). M0 không có ảnh nên trả rỗng."""
    if condition == "M0_text_only":
        return {"reference_paths": [], "reference_records": []}  # M0: thuần text, không ảnh

    if brief_id not in references:
        raise ValueError(f"No retrieval references found for brief {brief_id}")

    refs = references[brief_id]
    if condition == "M1_random":
        selected = [refs["M1_random"]]
    elif condition == "M2_top1":
        selected = [refs["M2_top1"]]
    elif condition == "M3_topk":
        selected = refs["M3_topk"]
    else:
        raise ValueError(f"Unknown condition: {condition}")

    selected = [item for item in selected if item]
    return {
        "reference_paths": [item["local_path"] for item in selected if item.get("local_path")],
        "reference_records": selected,
    }


def output_path(condition: str, brief_id: int, seed_index: int) -> str:
    return str(Path("outputs") / "generated" / condition / f"brief_{brief_id:03d}_seed_{seed_index + 1}.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--briefs", type=Path, default=BRIEFS_JSON)
    parser.add_argument("--retrieval-results", type=Path, default=RETRIEVAL_RESULTS)
    parser.add_argument("--output", type=Path, default=PROMPTS_JSON)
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
    # Sinh ma trận job: 50 brief × 4 điều kiện × N seed = tổng số ảnh cần sinh.
    for brief in briefs:
        brief_id = int(brief["id"])
        # Dựng prompt MỘT LẦN cho mỗi brief rồi tái dùng cho cả 4 điều kiện -> đảm bảo
        # "cùng prompt" (nguyên tắc cô lập biến của thí nghiệm).
        positive_prompt = build_positive_prompt(brief)

        for condition in CONDITIONS:
            refs = reference_payload(condition, brief_id, references)

            for seed_index in range(args.seeds_per_condition):
                # seed quyết định "nhiễu ngẫu nhiên" ban đầu của SDXL. Công thức này tạo seed
                # KHÁC NHAU nhưng CÓ QUY LUẬT cho từng (brief, điều kiện, lần) -> tái lập được.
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
                        "negative_prompt": build_negative_prompt(brief),
                        "reference_paths": refs["reference_paths"],
                        "reference_records": refs["reference_records"],
                        "output_path": output_path(condition, brief_id, seed_index),
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=2)

    print(f"Saved prompts/jobs: {args.output}")
    print(f"Jobs written: {len(jobs)}")
    print(f"Briefs: {len(briefs)}")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Seeds per condition: {args.seeds_per_condition}")


if __name__ == "__main__":
    main()
