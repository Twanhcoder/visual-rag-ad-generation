#!/usr/bin/env python3
"""
================================================================================
VAI TRÒ TRONG PIPELINE RAG: Bước "INGESTION" (nạp dữ liệu) — xây kho tri thức.
================================================================================

File này nạp manifest ảnh vào ChromaDB (cơ sở dữ liệu vector), dùng mô hình CLIP
để biến mỗi tấm ảnh thành một "embedding" (vector số). Corpus hiện hành là Pitt
Ads đã lọc về 7 nhóm của đề tài.

Liên hệ kiến thức nền thầy đã giảng:
  - Một tấm ảnh trong máy tính BẢN CHẤT là một mảng/ma trận số (pixel RGB).
  - CLIP nhận ma trận pixel đó và "nén" lại thành một vector 512 chiều — gọi là
    embedding. Hai vector nằm gần nhau nếu nội dung ảnh giống nhau về ý nghĩa.
  - Nhờ vậy, sau này ta "tìm ảnh giống mô tả" bằng cách so sánh khoảng cách
    giữa các vector (đây chính là khâu Retrieval — truy hồi).

Vị trí trong toàn bộ quy trình RAG:
  [prepare_pitt_ads.py]          -> tạo pitt_ads_data.json (metadata ảnh)
  [ingest.py]  (FILE NÀY)        -> nhúng ảnh thành vector, lưu vào ChromaDB
  [retrieve.py / batch_retrieve] -> truy hồi ảnh tham chiếu theo truy vấn
  [generation/...]               -> sinh ảnh quảng cáo dựa trên ảnh tham chiếu

Usage:
    python ingestion/ingest.py
    python ingestion/ingest.py --data /path/to/manifest.json
    python ingestion/ingest.py --data datasets/pitt_ads_hf/pitt_ads_data.json
    python ingestion/ingest.py --batch-size 50 --limit 1000  # for testing
"""

import argparse
import io
import json
import time
from pathlib import Path

import chromadb
import clip
import requests
import torch
from PIL import Image
from tqdm import tqdm

# ----- Cấu hình đường dẫn và hằng số -----
DATA_FILE = Path(__file__).parent.parent / "datasets/pitt_ads_hf/pitt_ads_data.json"
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"          # nơi lưu cơ sở dữ liệu vector
COLLECTION_NAME = "social_images"                                # tên "bảng" trong ChromaDB
BATCH_SIZE = 100                                                 # số ảnh ghi vào DB mỗi lần (gom theo lô cho nhanh)
BASE_DIR = Path(__file__).parent.parent

# Chọn thiết bị tính toán: "mps" = GPU của máy Mac (Apple Silicon), nếu không có thì dùng CPU.
device = "mps" if torch.backends.mps.is_available() else "cpu"


def load_clip():
    """Tải mô hình CLIP ViT-B/32 (biến ảnh/chữ -> vector). eval() = chế độ suy luận, không huấn luyện."""
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    return model, preprocess


def fetch_image(url: str, timeout: int = 10, retries: int = 3) -> Image.Image | None:
    """Tải 1 ảnh từ URL về bộ nhớ. Có cơ chế thử lại (retry) để chịu được lỗi mạng tạm thời."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=timeout)
            # Mã 429 = server báo "gửi quá nhiều request" -> chờ lâu hơn rồi thử lại.
            if resp.status_code == 429:
                wait = 60 * (attempt + 1)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            # Mở ảnh từ chuỗi byte và ép về hệ màu RGB (3 kênh đỏ-lục-lam) cho đồng nhất.
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
        except Exception:
            # Nếu lỗi mà vẫn còn lượt thử: chờ theo cấp số nhân (1s, 2s, 4s...) rồi thử lại.
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return None  # Thất bại sau mọi lần thử -> trả None để vòng lặp chính bỏ qua ảnh này.


def open_record_image(record: dict) -> tuple[Image.Image | None, bool]:
    """Mở ảnh local nếu manifest có đường dẫn; nếu không thì tải URL như pipeline cũ.

    Trả về ``(image, is_local)`` để vòng lặp ingestion không sleep 50 ms đối với
    ảnh Pitt Ads đã nằm trên đĩa. Đường dẫn tương đối luôn được resolve từ root
    project, không phụ thuộc thư mục đang chạy lệnh.
    """
    local_value = record.get("thumb_local_path") or record.get("local_path")
    if local_value:
        local_path = Path(local_value)
        if not local_path.is_absolute():
            local_path = BASE_DIR / local_path
        try:
            with Image.open(local_path) as opened:
                return opened.convert("RGB"), True
        except (OSError, ValueError):
            return None, True

    url = record.get("thumb") or record.get("url")
    if not url:
        return None, False
    return fetch_image(url), False


def embed_image(model, preprocess, img: Image.Image) -> list[float]:
    """
    Biến 1 tấm ảnh thành 1 vector embedding. Đây là bước "nén ý nghĩa" cốt lõi.

    Quy trình: ảnh PIL -> ma trận pixel chuẩn hoá -> CLIP -> vector số.
    """
    # preprocess: resize + chuẩn hoá ảnh thành tensor (ma trận số) đúng định dạng CLIP cần.
    # unsqueeze(0): thêm chiều "batch" để có dạng [1, 3, 224, 224] (1 ảnh, 3 kênh màu).
    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():  # tắt tính đạo hàm/gradient vì ta chỉ suy luận, không huấn luyện -> nhanh & nhẹ.
        vec = model.encode_image(tensor)            # CLIP "đọc" ma trận pixel -> ra vector
        vec = vec / vec.norm(dim=-1, keepdim=True)  # chuẩn hoá vector về độ dài 1 (để so sánh cosine sau này)
    return vec.squeeze().cpu().tolist()             # đưa về list Python để ChromaDB lưu được


def build_text(record: dict) -> str:
    """Ghép mô tả + tag thành một câu text mô tả ảnh (lưu kèm metadata để con người đọc/đối chiếu)."""
    if record.get("text"):
        return str(record["text"])
    desc = record.get("description") or ""
    tags = record.get("tags") or []
    tag_str = ", ".join(tags) if tags else ""
    parts = [p for p in [desc, tag_str] if p]  # bỏ phần rỗng
    return ". ".join(parts) if parts else "photo"  # nếu không có gì -> mặc định "photo"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=None, help="Process only N records (for testing)")
    args = parser.parse_args()

    print(f"Device: {device}")
    print(f"Loading CLIP ViT-B/32...")
    model, preprocess = load_clip()

    print(f"Connecting to ChromaDB at {args.chroma_dir}...")
    # PersistentClient: ChromaDB lưu xuống ổ đĩa (không mất khi tắt máy).
    client = chromadb.PersistentClient(path=str(args.chroma_dir))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        # "hnsw:space": "cosine" -> dùng độ tương đồng cosine để đo "gần/xa" giữa các vector.
        # HNSW là thuật toán đánh chỉ mục giúp tìm vector gần nhất rất nhanh trên kho lớn.
        metadata={"hnsw:space": "cosine"},
    )

    # Lấy danh sách id đã có sẵn -> để chạy lại nhiều lần mà không nhúng trùng (idempotent).
    existing_ids = set(collection.get(include=[])["ids"])
    print(f"Existing records in ChromaDB: {len(existing_ids)}")

    print(f"Loading {args.data}...")
    with open(args.data, encoding="utf-8") as f:
        records = json.load(f)

    if args.limit:
        records = records[: args.limit]

    # Chỉ giữ lại ảnh CHƯA có trong DB -> tiết kiệm thời gian khi chạy bổ sung.
    to_ingest = [r for r in records if r["id"] not in existing_ids]
    print(f"Records to ingest: {len(to_ingest)} (skipping {len(records) - len(to_ingest)} already done)")

    if not to_ingest:
        print("Nothing to ingest. ChromaDB is up to date.")
        return

    # 3 list song song: id ảnh, vector embedding, và metadata. Gom đủ 1 lô thì ghi 1 lần.
    ids_batch, embeddings_batch, metadatas_batch = [], [], []
    skipped = 0  # đếm số ảnh tải lỗi để báo cáo cuối

    for record in tqdm(to_ingest, desc="Ingesting"):  # tqdm = thanh tiến độ
        # Pitt Ads dùng thumbnail local; Unsplash giữ nguyên cơ chế tải URL cũ.
        img, is_local = open_record_image(record)
        if img is None:
            skipped += 1
            continue  # tải lỗi -> bỏ qua ảnh này
        if not is_local:
            time.sleep(0.05)  # ảnh remote: nghỉ 50ms để tránh CDN chặn vì gọi dồn dập

        # ----- Bước cốt lõi: ảnh -> vector embedding -----
        embedding = embed_image(model, preprocess, img)

        ids_batch.append(record["id"])
        embeddings_batch.append(embedding)
        # Metadata: lưu kèm thông tin gốc của ảnh. Các trường dạng list/dict phải đóng gói
        # thành chuỗi JSON vì ChromaDB chỉ chấp nhận metadata kiểu nguyên thuỷ (str/int/float).
        metadata = {
            "source": record.get("source", "unsplash"),
            "url": record.get("url") or record.get("local_path") or "",
            "thumb": record.get("thumb") or record.get("thumb_local_path") or record.get("url") or "",
            "local_path": record.get("local_path", ""),
            "thumb_local_path": record.get("thumb_local_path", ""),
            "description": record.get("description") or "",
            "tags": json.dumps(record.get("tags") or []),
            "likes": record.get("likes", 0),
            "exif": json.dumps(record.get("exif") or {}),
            "colors": json.dumps(record.get("colors") or []),
            "text": build_text(record),
        }
        # Các trường provenance/nhãn Pitt Ads đều là scalar nên lưu trực tiếp
        # trong ChromaDB để có thể filter theo source hoặc nhóm ngành.
        for field in [
            "dataset_repo", "dataset_revision", "source_path", "sha256",
            "source_shard", "source_shard_row",
            "pitt_topic_id", "pitt_topic", "pitt_topic_description",
            "topic_votes", "topic_valid_votes", "topic_confidence",
            "primary_target_category", "primary_target_category_vi", "label_method",
            "quality_score", "hf_row_index",
        ]:
            value = record.get(field)
            if value is not None:
                metadata[field] = value
        for field in [
            "target_categories", "target_category_labels_vi", "label_methods",
            "sentiments", "strategies_raw", "symbols", "qa_action", "qa_reason",
            "qa_combined_action_reason", "slogans", "raw_topic_values",
        ]:
            metadata[field] = json.dumps(record.get(field) or [], ensure_ascii=False)
        metadatas_batch.append(metadata)

        # Đủ 1 lô -> ghi xuống ChromaDB rồi xoá lô để gom lô mới (ghi theo lô nhanh hơn ghi từng cái).
        if len(ids_batch) >= args.batch_size:
            collection.add(ids=ids_batch, embeddings=embeddings_batch, metadatas=metadatas_batch)
            ids_batch, embeddings_batch, metadatas_batch = [], [], []

    # Ghi nốt lô cuối còn dư (chưa đủ batch_size nhưng vẫn cần lưu).
    if ids_batch:
        collection.add(ids=ids_batch, embeddings=embeddings_batch, metadatas=metadatas_batch)

    total = collection.count()
    print(f"\nDone. ChromaDB now has {total} records. Skipped (download failed): {skipped}")


if __name__ == "__main__":
    main()
