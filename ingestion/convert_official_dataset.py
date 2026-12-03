#!/usr/bin/env python3
"""
================================================================================
VAI TRÒ TRONG PIPELINE RAG: Bước "tiền xử lý dữ liệu" — đứng TRƯỚC ingest.py.
================================================================================

Bộ dữ liệu gốc Unsplash được phát hành dưới dạng nhiều file CSV rời rạc:
  - photos.csv000   : thông tin ảnh (URL, mô tả, lượt tải, kích thước, EXIF máy ảnh)
  - keywords.csv000 : từ khoá/nhãn của ảnh (mỗi ảnh nhiều dòng)
  - colors.csv000   : bảng màu chủ đạo của ảnh (mỗi ảnh nhiều dòng)

File này GỘP 3 nguồn đó lại theo photo_id, làm sạch, rồi xuất ra MỘT file JSON
duy nhất (unsplash_data.json) — chính là đầu vào cho ingest.py.

Nói cách khác: đây là khâu "dọn nguyên liệu" trước khi đưa vào lò embedding.

Lưu ý: file CSV của Unsplash dùng dấu TAB (\\t) ngăn cách cột, không phải dấu phẩy.
"""
import csv
import json
from pathlib import Path
import sys

# ----- Đường dẫn các file đầu vào/đầu ra -----
BASE_DIR = Path(__file__).parent.parent
DATASET_DIR = BASE_DIR / "unsplash-research-dataset-lite-latest"
PHOTOS_FILE = DATASET_DIR / "photos.csv000"      # bảng ảnh chính
KEYWORDS_FILE = DATASET_DIR / "keywords.csv000"  # bảng từ khoá
COLORS_FILE = DATASET_DIR / "colors.csv000"      # bảng màu
OUTPUT_FILE = BASE_DIR / "unsplash_data.json"    # kết quả gộp -> đầu vào của ingest.py

def safe_int(val):
    """Chuyển chuỗi -> số nguyên an toàn. Ô trống hoặc lỗi -> trả None thay vì làm crash."""
    if not val or val.strip() == "":
        return None
    try:
        return int(val)
    except ValueError:
        return None

def safe_float(val):
    """Chuyển chuỗi -> số thực an toàn. Ô trống hoặc lỗi -> trả None thay vì làm crash."""
    if not val or val.strip() == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None

def main():
    if not DATASET_DIR.exists():
        print(f"Error: Dataset directory {DATASET_DIR} does not exist.")
        sys.exit(1)

    # ============================================================
    # BƯỚC 1: Đọc bảng MÀU -> gom tất cả màu của cùng 1 ảnh vào 1 list.
    # ============================================================
    print("Step 1: Reading colors from colors.csv000...")
    photo_colors = {}  # cấu trúc: { photo_id: [ {hex, name, coverage}, ... ] }
    if not COLORS_FILE.exists():
        print(f"Error: Colors file {COLORS_FILE} not found.")
        sys.exit(1)

    with open(COLORS_FILE, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        # Headers: photo_id, hex, red, green, blue, keyword, coverage, score
        count = 0
        for row in reader:
            photo_id = row.get("photo_id")
            hex_val = row.get("hex")
            name = row.get("keyword")
            coverage_str = row.get("coverage")
            
            if not photo_id or not hex_val:
                continue
            
            coverage = safe_float(coverage_str) or 0.0  # coverage = % diện tích ảnh mà màu này chiếm

            if photo_id not in photo_colors:
                photo_colors[photo_id] = []

            photo_colors[photo_id].append({
                "hex": hex_val,
                "name": name or "",
                "coverage": coverage
            })
            count += 1
            if count % 100000 == 0:  # in tiến độ mỗi 100k dòng (file rất lớn, hàng triệu dòng)
                print(f"  Processed {count} color mappings...")

    # Sắp xếp màu của mỗi ảnh theo coverage giảm dần -> màu chủ đạo nhất đứng đầu list.
    for photo_id in photo_colors:
        photo_colors[photo_id].sort(key=lambda x: x["coverage"], reverse=True)

    print(f"Loaded color profiles for {len(photo_colors)} photos.")

    # ============================================================
    # BƯỚC 2: Đọc bảng TỪ KHOÁ -> lọc lấy những từ khoá đáng tin, gom theo ảnh.
    # ============================================================
    print("\nStep 2: Reading keywords from keywords.csv000...")
    photo_keywords = {}  # cấu trúc: { photo_id: [ "keyword1", "keyword2", ... ] }
    if not KEYWORDS_FILE.exists():
        print(f"Error: Keywords file {KEYWORDS_FILE} not found.")
        sys.exit(1)

    with open(KEYWORDS_FILE, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        # Headers: photo_id, keyword, ai_service_1_confidence, ai_service_2_confidence, suggested_by_user, user_suggestion_source
        count = 0
        for row in reader:
            photo_id = row.get("photo_id")
            keyword = row.get("keyword")
            if not photo_id or not keyword:
                continue
            
            conf1_str = row.get("ai_service_1_confidence")
            conf2_str = row.get("ai_service_2_confidence")
            sugg_str = row.get("suggested_by_user")

            c1 = safe_float(conf1_str) or 0.0  # độ tự tin của dịch vụ AI gán nhãn thứ 1 (thang 0-100)
            c2 = safe_float(conf2_str) or 0.0  # độ tự tin của dịch vụ AI gán nhãn thứ 2 (thang 0-1)
            is_suggested = (sugg_str == "t")   # "t" = true: từ khoá do người dùng tự gắn

            # Lọc chất lượng: chỉ giữ từ khoá do NGƯỜI gắn, HOẶC AI đủ tự tin (>=50% / >=0.5).
            # Mục đích: bỏ nhãn rác để embedding/metadata sạch hơn.
            if is_suggested or c1 >= 50.0 or c2 >= 0.5:
                if photo_id not in photo_keywords:
                    photo_keywords[photo_id] = []
                photo_keywords[photo_id].append(keyword)
            
            count += 1
            if count % 100000 == 0:
                print(f"  Processed {count} keyword mappings...")

    print(f"Loaded keywords for {len(photo_keywords)} unique photos.")

    # ============================================================
    # BƯỚC 3: Đọc bảng ẢNH chính, rồi GHÉP màu + từ khoá đã chuẩn bị ở Bước 1-2 vào từng ảnh.
    # ============================================================
    print("\nStep 3: Parsing photos from photos.csv000...")
    if not PHOTOS_FILE.exists():
        print(f"Error: Photos file {PHOTOS_FILE} not found.")
        sys.exit(1)

    records = []  # danh sách bản ghi cuối cùng sẽ xuất ra JSON
    with open(PHOTOS_FILE, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        # Headers include: photo_id, photo_url, photo_image_url, photo_width, photo_height, stats_downloads, photo_description, ai_description, etc.
        for row in reader:
            photo_id = row.get("photo_id")
            image_url_base = row.get("photo_image_url")
            if not photo_id or not image_url_base:
                continue

            # Unsplash cho phép yêu cầu kích thước ảnh ngay trên URL (tham số ?w=).
            # url = bản 1080px (dùng để sinh ảnh), thumb = bản 200px (dùng để embed nhanh).
            url = f"{image_url_base}?w=1080&auto=format&fit=crop&q=80"
            thumb = f"{image_url_base}?w=200&auto=format&fit=crop&q=80"

            # Mô tả: ưu tiên mô tả do người viết, nếu trống thì lấy mô tả do AI sinh.
            description = row.get("photo_description") or row.get("ai_description") or ""

            # stats_downloads = số lượt tải -> dùng làm tín hiệu "độ phổ biến" để rerank sau này.
            downloads_str = row.get("stats_downloads") or "0"
            downloads = safe_int(downloads_str) or 0

            width = safe_int(row.get("photo_width")) or 0
            height = safe_int(row.get("photo_height")) or 0

            # EXIF = metadata kỹ thuật do máy ảnh ghi lại (hãng máy, ISO, khẩu độ, tiêu cự...).
            # Hữu ích để phân tích "phong cách chụp" của ảnh tham chiếu.
            exif = {
                "camera_make": row.get("exif_camera_make") or "",
                "camera_model": row.get("exif_camera_model") or "",
                "iso": safe_int(row.get("exif_iso")),
                "aperture": safe_float(row.get("exif_aperture_value")),
                "focal_length": safe_float(row.get("exif_focal_length")),
                "exposure_time": row.get("exif_exposure_time") or ""
            }

            # Tra cứu từ khoá & màu của ảnh này từ 2 dict đã dựng ở Bước 1-2 (ghép theo photo_id).
            tags = photo_keywords.get(photo_id, [])
            colors = photo_colors.get(photo_id, [])

            records.append({
                "id": photo_id,
                "url": url,
                "thumb": thumb,
                "description": description.strip(),
                "tags": tags,
                "likes": downloads,
                "width": width,
                "height": height,
                "exif": exif,
                "colors": colors
            })

    print(f"Compiled {len(records)} photo records.")

    # BƯỚC 4: Ghi tất cả bản ghi đã gộp ra file JSON (ensure_ascii=False để giữ tiếng Việt có dấu).
    print(f"\nStep 4: Writing output to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, mode="w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"Success! {len(records)} records saved successfully.")

if __name__ == "__main__":
    main()
