#!/usr/bin/env python3
"""
================================================================================
VAI TRÒ TRONG PIPELINE RAG: Bước "RETRIEVAL" (truy hồi) — phiên bản 1 truy vấn.
================================================================================

Đây là khâu "R" trong RAG (Retrieval-Augmented Generation): cho 1 câu mô tả
(text), tìm trong ChromaDB ra tấm ảnh phù hợp nhất, rồi lưu vào thư mục input
của ComfyUI để dùng làm ẢNH THAM CHIẾU khi sinh ảnh mới.

Cơ chế cốt lõi (liên hệ bài toán tối ưu hoá thầy giảng):
  - Câu text -> CLIP -> vector truy vấn (cùng "không gian" với vector ảnh).
  - So sánh vector truy vấn với mọi vector ảnh bằng cosine similarity.
  - "Độ vênh" ở đây là khoảng cách giữa 2 vector: càng nhỏ thì ảnh càng khớp.
  - Sau đó rerank: kết hợp độ giống + độ phổ biến để chọn ảnh tốt nhất.

Đây là bản dùng tay cho 1 truy vấn. Bản chạy hàng loạt cho thí nghiệm 50 brief
nằm ở generation/batch_retrieve.py.

Usage:
    python ingestion/retrieve.py "cozy morning coffee setup"
    python ingestion/retrieve.py "minimal workspace" --top-k 5
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import time
import requests

import chromadb
import clip
import torch

# Paths
BASE_DIR = Path(__file__).parent.parent
CHROMA_DIR = BASE_DIR / "chroma_db"
COMFYUI_INPUT_DIR = BASE_DIR / "ComfyUI" / "input"
COLLECTION_NAME = "social_images"

device = "mps" if torch.backends.mps.is_available() else "cpu"

def load_clip():
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()
    return model

def embed_text(model, text: str) -> list[float]:
    """Biến 1 câu text -> vector embedding (cùng không gian với vector ảnh) để đem đi so sánh."""
    tokens = clip.tokenize([text]).to(device)  # cắt câu thành token số mà CLIP hiểu được
    with torch.no_grad():                       # chỉ suy luận, không huấn luyện
        vec = model.encode_text(tokens)         # CLIP "đọc" câu -> ra vector
        vec = vec / vec.norm(dim=-1, keepdim=True)  # chuẩn hoá độ dài 1 để dùng cosine
    return vec.squeeze().cpu().tolist()

def rerank(metadatas: list, distances: list, top_k: int, alpha: float = 0.9) -> list:
    """
    Sắp xếp lại kết quả: kết hợp ĐỘ GIỐNG (similarity) và ĐỘ PHỔ BIẾN (likes/downloads).

    Ý tưởng: ảnh giống nhất chưa chắc đẹp/chuyên nghiệp nhất. Ưu tiên ảnh vừa khớp
    nội dung vừa được nhiều người tải -> chất lượng thường tốt hơn.
    alpha=0.9 nghĩa là độ giống chiếm 90%, độ phổ biến chỉ là yếu tố phụ (tiebreaker).
    """
    likes_list = [m.get("likes", 0) for m in metadatas]
    sources = {m.get("source", "unsplash") for m in metadatas}
    use_popularity = len(sources) == 1
    # Chuẩn hoá likes theo thang log để 1 ảnh "triệu like" không lấn át hoàn toàn.
    max_log = math.log1p(max(likes_list)) if max(likes_list) > 0 else 1.0

    scored = []
    for meta, dist, likes in zip(metadatas, distances, likes_list):
        sim_score = 1 - dist                               # đổi khoảng cách cosine -> độ giống [0,1]
        likes_norm = math.log1p(likes) / max_log if use_popularity else 0.0
        final_score = alpha * sim_score + (1 - alpha) * likes_norm  # điểm tổng = trung bình có trọng số
        scored.append((meta, sim_score, likes_norm, final_score))

    # Sắp giảm dần theo điểm tổng rồi lấy top_k ảnh đầu bảng.
    scored.sort(key=lambda x: x[3], reverse=True)
    return scored[:top_k]

def download_image(url: str, dest_path: Path):
    """Tải ảnh tham chiếu từ URL về và lưu vào thư mục input của ComfyUI."""
    try:
        print(f"Downloading reference image from: {url}")
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        
        # Ensure directories exist
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(dest_path, "wb") as f:
            f.write(resp.content)
        print(f"✅ Saved reference image to: {dest_path.resolve()}")
        return True
    except Exception as e:
        print(f"❌ Failed to download image: {str(e)}")
        return False

def materialize_image(metadata: dict, dest_path: Path) -> bool:
    """Ưu tiên copy ảnh Pitt Ads local; fallback tải URL cho corpus cũ."""
    local_value = metadata.get("local_path") or metadata.get("thumb_local_path")
    if local_value:
        source_path = Path(local_value)
        if not source_path.is_absolute():
            source_path = BASE_DIR / source_path
        if not source_path.is_file():
            print(f"❌ Local reference does not exist: {source_path}")
            return False
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, dest_path)
        print(f"✅ Copied local reference to: {dest_path.resolve()}")
        return True

    image_url = metadata.get("url") or metadata.get("thumb")
    if not image_url:
        print("❌ Result has neither local_path nor URL")
        return False
    return download_image(image_url, dest_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str, help="Search query (e.g., ad brief)")
    parser.add_argument("--top-k", type=int, default=3, help="Number of search candidates")
    parser.add_argument("--output-name", type=str, default="reference_image.jpg", help="Target filename in ComfyUI input folder")
    args = parser.parse_args()

    print(f"Device: {device}")
    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    total = collection.count()
    print(f"Total images in ChromaDB: {total}")
    
    if total == 0:
        print("Error: ChromaDB has no records. Run ingest.py first.")
        sys.exit(1)

    print("Loading CLIP ViT-B/32...")
    model = load_clip()

    print(f"Querying for: \"{args.query}\"")
    embedding = embed_text(model, args.query)  # câu truy vấn -> vector

    t0 = time.perf_counter()  # bấm giờ để đo độ trễ tìm kiếm (latency)
    # Truy vấn ChromaDB: lấy ~20 ứng viên gần nhất (lấy rộng để rerank còn lựa chọn).
    results = collection.query(
        query_embeddings=[embedding],
        n_results=min(20, total),
        include=["metadatas", "distances"]
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    print(f"Search completed in {latency_ms:.1f}ms")

    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    if not metadatas:
        print("No matching results found.")
        sys.exit(0)

    # Sắp xếp lại theo điểm tổng (độ giống + độ phổ biến) rồi lấy top_k.
    reranked = rerank(metadatas, distances, top_k=args.top_k)

    print("\n--- Search Results ---")
    for i, (meta, sim, likes_norm, final) in enumerate(reranked):
        desc = meta.get("description") or "(no description)"
        try:
            tags = json.loads(meta.get("tags", "[]"))[:5]
        except Exception:
            tags = []
        tags_str = ", ".join(tags)

        print(f"{i+1}. [Score: {final:.3f} | Sim: {sim:.3f} | Downloads: {meta.get('likes', 0)}] {desc[:60]}...")
        if tags_str:
            print(f"   Tags: {tags_str}")
        source_ref = meta.get("local_path") or meta.get("url") or "(missing)"
        print(f"   Source: {source_ref[:80]}...")

    # Tải ảnh đứng đầu (top-1) về thư mục input của ComfyUI để dùng làm ảnh tham chiếu.
    top_meta = reranked[0][0]  # reranked[0] = (meta, sim, likes_norm, final); lấy phần meta
    # Dùng URL bản thường (chứa ?w=1080) để có ảnh đủ lớn khi sinh ảnh.
    dest_file = COMFYUI_INPUT_DIR / args.output_name
    materialize_image(top_meta, dest_file)

if __name__ == "__main__":
    main()
