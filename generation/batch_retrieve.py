#!/usr/bin/env python3
"""
================================================================================
VAI TRÒ TRONG PIPELINE RAG: Bước "RETRIEVAL hàng loạt" cho THÍ NGHIỆM 50 brief.
================================================================================

Khác với ingestion/retrieve.py (chạy 1 truy vấn thủ công), file này chạy TỰ ĐỘNG
cho toàn bộ 50 brief, chuẩn bị sẵn ẢNH THAM CHIẾU cho 3 nhóm thí nghiệm để so sánh:

    M1 (random) : SDXL + 1 ảnh tham chiếu LẤY NGẪU NHIÊN (nhóm đối chứng)
    M2 (top-1)  : SDXL + 1 ảnh tham chiếu GIỐNG NHẤT (top-1 truy hồi)
    M3 (top-k)  : SDXL + k ảnh tham chiếu giống nhất + lọc ĐA DẠNG (tránh trùng lặp)

Mục đích khoa học: cô lập biến "chiến lược chọn ảnh tham chiếu" để xem RAG (M2,M3)
có thực sự tốt hơn baseline ngẫu nhiên (M1) hay không.

Đầu vào : briefs.json (từ parse_briefs.py) + ChromaDB (từ ingest.py)
Đầu ra  : outputs/retrieval_results.json (danh sách ảnh tham chiếu + điểm số),
          và các file ảnh tải về trong outputs/references/{random,top1,topk}/

Usage:
    python generation/batch_retrieve.py --dry-run --limit 3
    python generation/batch_retrieve.py
    python generation/batch_retrieve.py --top-k 3 --candidate-k 30 --seed 2026
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import chromadb
import clip
import requests
import torch


BASE_DIR = Path(__file__).parent.parent
BRIEFS_JSON = BASE_DIR / "briefs.json"
CHROMA_DIR = BASE_DIR / "chroma_db"
OUTPUT_DIR = BASE_DIR / "outputs"
COLLECTION_NAME = "social_images"

REQUIRED_BRIEF_FIELDS = [
    "id",
    "title",
    "product",
    "customer",
    "message",
    "style",
    "context",
    "colors",
    "channels",
    "search_query",
]

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_briefs(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Brief file not found: {path}")

    with open(path, encoding="utf-8") as f:
        briefs = json.load(f)

    if not isinstance(briefs, list):
        raise ValueError("briefs.json must contain a list of brief objects")

    if limit is not None:
        briefs = briefs[:limit]

    validate_briefs(briefs)
    return briefs


def validate_briefs(briefs: list[dict[str, Any]]) -> None:
    """Kiểm tra dữ liệu brief đầu vào: đủ trường bắt buộc và không trùng ID. Lỗi -> dừng ngay."""
    errors = []
    seen_ids = set()

    for idx, brief in enumerate(briefs, start=1):
        # Tìm các trường bắt buộc bị thiếu/để trống.
        missing = [field for field in REQUIRED_BRIEF_FIELDS if not brief.get(field)]
        if missing:
            errors.append(f"Brief at position {idx} is missing: {', '.join(missing)}")

        # Phát hiện ID trùng -> tránh ghi đè kết quả của nhau.
        brief_id = brief.get("id")
        if brief_id in seen_ids:
            errors.append(f"Duplicate brief id: {brief_id}")
        seen_ids.add(brief_id)

    # "Fail fast": có lỗi thì báo hết một lượt rồi dừng, thay vì chạy nửa chừng mới hỏng.
    if errors:
        raise ValueError("Invalid briefs:\n" + "\n".join(errors))


def load_clip_model():
    model, _ = clip.load("ViT-B/32", device=DEVICE)
    model.eval()
    return model


def embed_text(model, text: str) -> list[float]:
    """Câu truy vấn (search_query của brief) -> vector embedding, để so khớp với vector ảnh."""
    tokens = clip.tokenize([text]).to(DEVICE)
    with torch.no_grad():
        vec = model.encode_text(tokens)
        vec = vec / vec.norm(dim=-1, keepdim=True)  # chuẩn hoá để dùng cosine similarity
    return vec.squeeze().cpu().tolist()


def relevance_rerank(
    metadatas: list[dict[str, Any]],
    distances: list[float],
    embeddings: list[list[float]],
    top_k: int,
    alpha: float = 0.9,
) -> list[dict[str, Any]]:
    """
    Chấm điểm lại các ứng viên = 0.9*độ_giống + 0.1*độ_phổ_biến, rồi sắp giảm dần.
    Giống hàm rerank ở retrieve.py nhưng giữ thêm 'embedding' của từng ảnh để bước
    lọc đa dạng (diverse_top_k) phía sau còn so sánh ảnh-với-ảnh.
    """
    likes_list = [int(meta.get("likes", 0) or 0) for meta in metadatas]
    # ``likes`` của Unsplash và Pitt Ads không cùng thang đo (Pitt không có
    # trường này). Khi truy hồi trên corpus trộn, dùng popularity sẽ tạo thiên
    # lệch hệ thống về Unsplash, nên chỉ dùng nó khi tất cả ứng viên cùng nguồn.
    sources = {meta.get("source", "unsplash") for meta in metadatas}
    use_popularity = len(sources) == 1
    max_log = math.log1p(max(likes_list)) if likes_list and max(likes_list) > 0 else 1.0

    scored = []
    for rank, (meta, dist, likes, embedding) in enumerate(zip(metadatas, distances, likes_list, embeddings), start=1):
        sim_score = 1 - dist                          # khoảng cách cosine -> độ giống [0,1]
        likes_norm = math.log1p(likes) / max_log if use_popularity else 0.0
        final_score = alpha * sim_score + (1 - alpha) * likes_norm  # điểm tổng có trọng số
        scored.append(
            {
                "rank": rank,
                "metadata": meta,
                "distance": dist,
                "similarity": sim_score,
                "likes_norm": likes_norm,
                "score": final_score,
                "embedding": embedding,
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Độ tương đồng cosine giữa 2 vector ĐÃ chuẩn hoá = tích vô hướng (dot product)."""
    return sum(x * y for x, y in zip(a, b))


def diverse_top_k(
    candidates: list[dict[str, Any]],
    top_k: int,
    mmr_lambda: float = 0.72,
) -> list[dict[str, Any]]:
    """
    Chọn k ảnh tham chiếu cho nhóm M3 bằng thuật toán MMR (Maximal Marginal Relevance).

    Vấn đề: nếu chỉ lấy top-k giống nhất, k ảnh đó thường na ná nhau -> kém đa dạng.
    MMR cân bằng 2 mục tiêu trái chiều:
      - Liên quan: ảnh phải khớp truy vấn (điểm 'score').
      - Đa dạng : ảnh mới không được quá giống các ảnh ĐÃ chọn.
    Công thức mỗi ứng viên: mmr = λ*score - (1-λ)*(độ_giống_lớn_nhất_với_ảnh_đã_chọn).
    λ=0.72 -> ưu tiên liên quan 72%, đa dạng 28%.
    """
    # Trường hợp đơn giản: chỉ cần 1 ảnh hoặc còn ít hơn 1 ứng viên -> khỏi tính MMR.
    if top_k <= 1 or len(candidates) <= 1:
        return candidates[:top_k]

    selected = [dict(candidates[0])]                              # luôn lấy ảnh giống nhất làm hạt giống
    remaining = [dict(candidate) for candidate in candidates[1:]]  # phần còn lại để xét dần

    # Lặp đến khi đủ k ảnh: mỗi vòng chọn thêm 1 ảnh có điểm MMR cao nhất.
    while remaining and len(selected) < top_k:
        best_item = None
        best_mmr = float("-inf")

        for item in remaining:
            # Ảnh ứng viên này giống NHẤT bao nhiêu so với những ảnh đã chọn?
            max_similarity_to_selected = max(
                cosine_similarity(item["embedding"], selected_item["embedding"])
                for selected_item in selected
            )
            # Điểm MMR: thưởng vì liên quan, phạt vì trùng lặp với ảnh đã chọn.
            mmr_score = mmr_lambda * item["score"] - (1 - mmr_lambda) * max_similarity_to_selected

            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_item = item

        if best_item is None:
            break

        best_item["diversity_score"] = best_mmr        # lưu lại điểm để debug/báo cáo
        selected.append(best_item)
        remaining = [item for item in remaining if item is not best_item]  # bỏ ảnh vừa chọn ra khỏi danh sách xét

    return selected


def normalize_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Bung các trường lưu dạng chuỗi JSON (tags/colors/exif) về lại list/dict cho dễ đọc/ghi."""
    normalized = dict(meta)

    for json_field in [
        "tags", "colors", "exif", "target_categories",
        "target_category_labels_vi", "label_methods", "sentiments",
        "strategies_raw", "symbols", "qa_action", "qa_reason",
        "qa_combined_action_reason", "slogans", "raw_topic_values",
    ]:
        value = normalized.get(json_field)
        if isinstance(value, str):  # chỉ parse nếu đang là chuỗi
            try:
                normalized[json_field] = json.loads(value)
            except json.JSONDecodeError:
                normalized[json_field] = value  # lỗi định dạng thì giữ nguyên chuỗi, không làm crash

    return normalized


def reference_record(
    brief: dict[str, Any],
    condition: str,
    selection: dict[str, Any],
    local_path: Path | None,
) -> dict[str, Any]:
    meta = normalize_metadata(selection["metadata"])
    return {
        "brief_id": brief["id"],
        "brief_title": brief["title"],
        "condition": condition,
        "local_path": str(local_path.relative_to(BASE_DIR)) if local_path else None,
        "source_url": meta.get("url"),
        "thumb_url": meta.get("thumb"),
        "source": meta.get("source", "unsplash"),
        "source_local_path": meta.get("local_path"),
        "dataset_repo": meta.get("dataset_repo"),
        "dataset_revision": meta.get("dataset_revision"),
        "primary_target_category": meta.get("primary_target_category"),
        "primary_target_category_vi": meta.get("primary_target_category_vi"),
        "pitt_topic": meta.get("pitt_topic"),
        "pitt_topic_id": meta.get("pitt_topic_id"),
        "topic_confidence": meta.get("topic_confidence"),
        "label_method": meta.get("label_method"),
        "description": meta.get("description"),
        "tags": meta.get("tags"),
        "colors": meta.get("colors"),
        "exif": meta.get("exif"),
        "likes": meta.get("likes", 0),
        "rank": selection.get("rank"),
        "distance": selection.get("distance"),
        "similarity": selection.get("similarity"),
        "likes_norm": selection.get("likes_norm"),
        "score": selection.get("score"),
        "diversity_score": selection.get("diversity_score"),
    }


def download_image(url: str, dest_path: Path, overwrite: bool = False) -> bool:
    """Tải 1 ảnh tham chiếu về đĩa. Đã có sẵn và không yêu cầu ghi đè -> bỏ qua cho nhanh."""
    if dest_path.exists() and not overwrite:
        return True

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    with open(dest_path, "wb") as f:
        f.write(response.content)

    return True


def reference_key(metadata: dict[str, Any]) -> str | None:
    """Khoá ổn định cho cả ảnh local Pitt Ads lẫn ảnh URL Unsplash."""
    return metadata.get("local_path") or metadata.get("url") or metadata.get("thumb")


def materialize_image(metadata: dict[str, Any], dest_path: Path, overwrite: bool = False) -> bool:
    """Copy ảnh local vào thư mục reference, hoặc tải URL theo pipeline cũ."""
    local_value = metadata.get("local_path") or metadata.get("thumb_local_path")
    if local_value:
        source_path = Path(local_value)
        if not source_path.is_absolute():
            source_path = BASE_DIR / source_path
        if not source_path.is_file():
            raise FileNotFoundError(f"Local reference does not exist: {source_path}")
        if dest_path.exists() and not overwrite:
            return True
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, dest_path)
        return True

    url = metadata.get("url") or metadata.get("thumb")
    if not url:
        raise RuntimeError("Reference has neither local_path nor URL")
    return download_image(url, dest_path, overwrite=overwrite)


def pick_random_reference(
    collection,
    all_ids: list[str],
    rng: random.Random,
    exclude_urls: set[str],
    min_short_side: int = 0,
    size_cache: "ShortSideCache | None" = None,
) -> dict[str, Any]:
    """
    Lấy 1 ảnh NGẪU NHIÊN cho nhóm đối chứng M1.
    Loại trừ các URL đã dùng ở M2/M3 để 3 nhóm không vô tình trùng ảnh (so sánh mới công bằng).
    rng có seed cố định -> kết quả tái lập được (chạy lại ra y hệt).
    """
    for _ in range(100):  # thử tối đa 100 lần để tránh kẹt nếu liên tục bốc trúng ảnh bị loại
        random_id = rng.choice(all_ids)
        result = collection.get(ids=[random_id], include=["metadatas"])
        metadata = result["metadatas"][0]
        key = reference_key(metadata)
        too_small = (
            min_short_side > 0
            and size_cache is not None
            and (size_cache.get(metadata) or 0) < min_short_side
        )
        if key and key not in exclude_urls and not too_small:
            return {
                "rank": None,
                "metadata": metadata,
                "distance": None,
                "similarity": None,
                "likes_norm": None,
                "score": None,
            }

    raise RuntimeError("Could not select a random reference after 100 attempts")


def load_industry_map(path: Path | None) -> dict[int, str]:
    """Brief id -> nhãn ngành khớp metadata `primary_target_category_vi` của kho Pitt Ads."""
    if path is None:
        return {}
    with open(path, encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


class ShortSideCache:
    """Cạnh ngắn của ảnh tham chiếu (đọc header bằng PIL, cache ra JSON để lần sau khỏi đọc lại)."""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, int] = json.loads(path.read_text()) if path.exists() else {}
        self.dirty = False

    def get(self, metadata: dict[str, Any]) -> int | None:
        key = metadata.get("local_path")
        if not key:
            return None
        if key not in self.data:
            from PIL import Image

            source = Path(key)
            source = source if source.is_absolute() else BASE_DIR / source
            try:
                with Image.open(source) as img:
                    self.data[key] = min(img.size)
            except OSError:
                return None
            self.dirty = True
        return self.data[key]

    def save(self) -> None:
        if self.dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data))


def query_references(
    collection,
    model,
    brief: dict[str, Any],
    candidate_k: int,
    industry: str | None = None,
    min_short_side: int = 0,
    size_cache: ShortSideCache | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Truy hồi candidate_k ảnh gần nhất cho 1 brief, rerank, trả về danh sách + thời gian truy vấn.

    industry: chỉ xét ảnh cùng ngành (Chroma `where`). min_short_side: bỏ ảnh có cạnh ngắn nhỏ hơn
    ngưỡng sau khi truy hồi (lấy rộng gấp 4 lần để vẫn đủ candidate_k)."""
    embedding = embed_text(model, brief["search_query"])  # truy vấn của brief -> vector

    started = time.perf_counter()
    # Lấy rộng candidate_k ứng viên (mặc định 30) để rerank/MMR còn đủ lựa chọn.
    # include "embeddings" vì bước MMR cần vector của từng ảnh để đo độ đa dạng.
    fetch_k = candidate_k * 4 if min_short_side > 0 else candidate_k
    query_kwargs: dict[str, Any] = {}
    if industry:
        query_kwargs["where"] = {"primary_target_category_vi": industry}
    results = collection.query(
        query_embeddings=[embedding],
        n_results=fetch_k,
        include=["metadatas", "distances", "embeddings"],
        **query_kwargs,
    )
    latency_ms = (time.perf_counter() - started) * 1000

    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    embeddings = results["embeddings"][0]

    if min_short_side > 0 and size_cache is not None:
        keep = [
            i for i, meta in enumerate(metadatas)
            if (size_cache.get(meta) or 0) >= min_short_side
        ][:candidate_k]
        metadatas = [metadatas[i] for i in keep]
        distances = [distances[i] for i in keep]
        embeddings = [embeddings[i] for i in keep]

    # rerank toàn bộ ứng viên (top_k = tất cả) rồi để hàm gọi tự cắt top-1 / top-k.
    candidates = relevance_rerank(metadatas, distances, embeddings, top_k=len(metadatas))
    return candidates, latency_ms


def ensure_output_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "random": output_dir / "references" / "random",
        "top1": output_dir / "references" / "top1",
        "topk": output_dir / "references" / "topk",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--briefs", type=Path, default=BRIEFS_JSON)
    parser.add_argument("--chroma-dir", type=Path, default=CHROMA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--industry-map", type=Path, default=None,
                        help="JSON {brief_id: nhãn ngành}; bật thì M2/M3 chỉ truy hồi trong cùng ngành")
    parser.add_argument("--min-short-side", type=int, default=0,
                        help="Bỏ ảnh tham chiếu có cạnh ngắn nhỏ hơn ngưỡng này (áp cho cả M1/M2/M3)")
    parser.add_argument("--dry-run", action="store_true", help="Create logs without downloading images")
    parser.add_argument("--overwrite", action="store_true", help="Download references again if files already exist")
    args = parser.parse_args()
    if not args.output_dir.is_absolute():
        args.output_dir = (BASE_DIR / args.output_dir).resolve()

    if args.top_k < 1:
        raise ValueError("--top-k must be >= 1")
    if args.candidate_k < args.top_k:
        raise ValueError("--candidate-k must be greater than or equal to --top-k")

    briefs = load_briefs(args.briefs, limit=args.limit)
    industry_map = load_industry_map(args.industry_map)
    size_cache = ShortSideCache(args.output_dir / "short_side_cache.json")
    output_dirs = ensure_output_dirs(args.output_dir)
    rng = random.Random(args.seed)

    print(f"Device: {DEVICE}")
    print(f"Loaded briefs: {len(briefs)}")
    print(f"Connecting to ChromaDB: {args.chroma_dir}")

    client = chromadb.PersistentClient(path=str(args.chroma_dir))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    total = collection.count()
    if total == 0:
        print("ChromaDB has no records. Run ingestion/ingest.py first.")
        sys.exit(1)

    all_ids = collection.get(include=[])["ids"]
    print(f"ChromaDB records: {total}")
    print("Loading CLIP ViT-B/32...")
    model = load_clip_model()

    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for idx, brief in enumerate(briefs, start=1):
        brief_id = int(brief["id"])
        stem = f"brief_{brief_id:03d}"
        print(f"[{idx}/{len(briefs)}] Brief #{brief_id:02d}: {brief['title']}")

        try:
            # B1: truy hồi & rerank ứng viên cho brief này.
            candidates, latency_ms = query_references(
                collection, model, brief, args.candidate_k,
                industry=industry_map.get(brief_id),
                min_short_side=args.min_short_side,
                size_cache=size_cache,
            )
            if len(candidates) < args.top_k:
                raise RuntimeError(f"Only {len(candidates)} candidates after filters (need {args.top_k})")
            top1 = candidates[0]                              # M2: ảnh giống nhất
            topk = diverse_top_k(candidates, top_k=args.top_k)  # M3: k ảnh giống + đa dạng (MMR)
            # B2: thu thập URL đã dùng ở M2/M3 để loại khỏi lựa chọn ngẫu nhiên M1.
            exclude_urls = {
                key for item in topk
                if (key := reference_key(item["metadata"]))
            }
            random_ref = pick_random_reference(
                collection, all_ids, rng, exclude_urls=exclude_urls,
                min_short_side=args.min_short_side, size_cache=size_cache,
            )  # M1

            local_paths = {
                "M1_random": output_dirs["random"] / f"{stem}.jpg",
                "M2_top1": output_dirs["top1"] / f"{stem}.jpg",
            }
            for topk_idx in range(len(topk)):
                local_paths[f"M3_topk_{topk_idx + 1}"] = output_dirs["topk"] / f"{stem}_{topk_idx + 1}.jpg"

            # Lập "kế hoạch tải": mỗi nhóm điều kiện gắn với 1 ảnh và 1 đường dẫn lưu.
            download_plan = [
                ("M1_random", random_ref, local_paths["M1_random"]),
                ("M2_top1", top1, local_paths["M2_top1"]),
                *[
                    (f"M3_topk_{topk_idx + 1}", selection, local_paths[f"M3_topk_{topk_idx + 1}"])
                    for topk_idx, selection in enumerate(topk)
                ],
            ]

            for condition, selection, local_path in download_plan:
                # --dry-run: chỉ ghi log/điểm số, KHÔNG tải ảnh (dùng để kiểm tra nhanh logic).
                if not args.dry_run:
                    materialize_image(selection["metadata"], local_path, overwrite=args.overwrite)

                record = reference_record(
                    brief=brief,
                    condition=condition,
                    selection=selection,
                    local_path=local_path,
                )
                record["query"] = brief["search_query"]
                record["retrieval_latency_ms"] = latency_ms if condition != "M1_random" else None
                record["dry_run"] = args.dry_run
                results.append(record)

            print(
                f"  top1 score={top1['score']:.3f}, "
                f"top-k={len(topk)}, latency={latency_ms:.0f}ms"
            )

        except Exception as exc:
            # 1 brief lỗi thì ghi lại và đi tiếp, KHÔNG để hỏng cả mẻ 50 brief.
            failure = {"brief_id": brief_id, "brief_title": brief["title"], "error": str(exc)}
            failures.append(failure)
            print(f"  ERROR: {exc}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    size_cache.save()
    results_path = args.output_dir / "retrieval_results.json"
    failures_path = args.output_dir / "retrieval_failures.json"

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(failures_path, "w", encoding="utf-8") as f:
        json.dump(failures, f, ensure_ascii=False, indent=2)

    print(f"\nSaved retrieval results: {results_path}")
    print(f"Saved retrieval failures: {failures_path}")
    print(f"Records written: {len(results)}")
    print(f"Failures: {len(failures)}")


if __name__ == "__main__":
    main()
