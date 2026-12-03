#!/usr/bin/env python3
"""
================================================================================
VAI TRÒ TRONG PIPELINE RAG: Bước "KIỂM THỬ / nghiệm thu" kho vector.
================================================================================

Sau khi ingest.py đã nạp ảnh xong, file này dùng để KIỂM TRA xem ChromaDB có
hoạt động đúng không, bằng cách bắn thử vài câu truy vấn mẫu (cả tiếng Việt lẫn
tiếng Anh) rồi in ra ảnh tìm được + thời gian phản hồi.

Mục đích kiểm thử:
  - Chất lượng: kết quả trả về có ăn nhập với câu hỏi không (đánh giá thủ công
    qua URL/mô tả/tag in ra màn hình).
  - Hiệu năng: mỗi truy vấn có dưới 500ms không (tiêu chí latency cho hệ thống).

File này KHÔNG ghi gì xuống đĩa, chỉ đọc và in — an toàn để chạy lại nhiều lần.

Usage:
    python ingestion/verify_chroma.py
    python ingestion/verify_chroma.py --top-k 5
"""

import argparse
import json
import math
import time
from pathlib import Path

import chromadb
import clip
import torch


CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "social_images"

# Danh sách câu truy vấn mẫu để kiểm thử — cố tình trộn tiếng Việt và tiếng Anh
# nhằm xem CLIP xử lý truy vấn đa ngôn ngữ ra sao.
TEST_INTENTS = [
    "hoàng hôn trên biển",
    "cà phê buổi sáng cozy",
    "minimal workspace",
    "street food Vietnam",
    "wedding flowers",
]

device = "mps" if torch.backends.mps.is_available() else "cpu"


def rerank(metadatas: list, distances: list, top_k: int, alpha: float = 0.9) -> list:
    """
    Rerank results combining similarity + likes score.
    alpha=0.9: similarity dominates, likes là tiebreaker.
    Normalize likes trong candidate set để tránh hardcode max.
    Trả về list of (meta, sim_score, likes_norm, final_score) đã sort.
    """
    likes_list = [m.get("likes", 0) for m in metadatas]
    max_log    = math.log1p(max(likes_list)) if max(likes_list) > 0 else 1.0

    scored = []
    for meta, dist, likes in zip(metadatas, distances, likes_list):
        sim_score   = 1 - dist                              # cosine similarity [0,1]
        likes_norm  = math.log1p(likes) / max_log           # log-normalize trong candidates [0,1]
        final_score = alpha * sim_score + (1 - alpha) * likes_norm
        scored.append((meta, sim_score, likes_norm, final_score))
    scored.sort(key=lambda x: x[3], reverse=True)
    return scored[:top_k]


def embed_text(model, text: str) -> list[float]:
    tokens = clip.tokenize([text]).to(device)
    with torch.no_grad():
        vec = model.encode_text(tokens)
        vec = vec / vec.norm(dim=-1, keepdim=True)
    return vec.squeeze().cpu().tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    print(f"Device: {device}")
    print("Loading CLIP ViT-B/32...")
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()

    client = chromadb.PersistentClient(path=str(args.chroma_dir))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    total = collection.count()
    print(f"ChromaDB records: {total}\n")

    if total == 0:
        print("No records yet — run ingest.py first.")
        return

    passed = 0  # đếm số truy vấn đạt tiêu chí latency
    for intent in TEST_INTENTS:
        embedding = embed_text(model, intent)  # câu mẫu -> vector

        t0 = time.perf_counter()  # bắt đầu bấm giờ
        results = collection.query(
            query_embeddings=[embedding],
            n_results=20,                    # lấy rộng 20 ứng viên để rerank có đủ lựa chọn
            include=["metadatas", "distances"],
        )
        latency_ms = (time.perf_counter() - t0) * 1000  # thời gian truy vấn (mili-giây)

        # Rerank rồi lấy top_k để in ra cho người đánh giá thủ công.
        reranked = rerank(results["metadatas"][0], results["distances"][0], top_k=args.top_k)

        print(f"Query: \"{intent}\" ({latency_ms:.0f}ms)")
        for i, (meta, sim, likes_norm, final) in enumerate(reranked):
            desc = meta.get("description") or "(no description)"
            try:
                tags = json.loads(meta.get("tags", "[]"))[:5]
            except Exception:
                tags = []
            tag_str = ", ".join(tags) if tags else ""

            # Metadata lưu dạng chuỗi JSON nên phải json.loads() để bung lại thành list/dict.
            # Bọc try/except để 1 bản ghi lỗi định dạng không làm hỏng cả vòng lặp in.
            try:
                colors = json.loads(meta.get("colors", "[]"))
                color_strs = [f"{c['name']} ({c['coverage']:.1%})" for c in colors[:3]]
                color_str = ", ".join(color_strs)
            except Exception:
                color_str = ""

            try:
                exif = json.loads(meta.get("exif", "{}"))
                exif_parts = []
                if exif.get("camera_make") or exif.get("camera_model"):
                    make = exif.get("camera_make", "").strip()
                    cam_model = exif.get("camera_model", "").strip()
                    camera = cam_model if cam_model.startswith(make) else f"{make} {cam_model}".strip()
                    if camera:
                        exif_parts.append(camera)
                if exif.get("iso"):
                    exif_parts.append(f"ISO {exif['iso']}")
                exif_str = " | ".join(exif_parts)
            except Exception:
                exif_str = ""

            print(f"  {i+1}. [final={final:.3f} | sim={sim:.3f} likes={likes_norm:.2f}] "
                  f"{desc[:55]}{'...' if len(desc)>55 else ''}")
            if tag_str:
                print(f"       tags: {tag_str}")
            if color_str:
                print(f"       colors: {color_str}")
            if exif_str:
                print(f"       camera: {exif_str}")
            print(f"       {meta.get('thumb', meta.get('url', ''))[:80]}")

        # Tiêu chí hiệu năng: 1 truy vấn phải hoàn tất dưới 500ms mới coi là đạt.
        latency_ok = latency_ms < 500
        print(f"  Latency: {'✅' if latency_ok else '⚠️ '} {latency_ms:.0f}ms\n")
        if latency_ok:
            passed += 1

    print(f"Latency check: {passed}/{len(TEST_INTENTS)} under 500ms")
    print("\nReview the URLs above to assess result relevance manually.")


if __name__ == "__main__":
    main()
