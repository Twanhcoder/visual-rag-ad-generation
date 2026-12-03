#!/usr/bin/env python3
"""Filter Unsplash to the seven thesis domains and optionally delete the rest.

The classifier combines two reproducible signals:

1. High-precision terms from the existing Unsplash description/tags.
2. CLIP similarity to the 50 actual thesis retrieval queries plus seven broad
   domain queries. For each query, only the best ranked images are retained.

Dry-run is the default. Destructive changes require ``--apply-delete``. When
applied, unrelated Unsplash IDs are deleted from ``social_images``, retained
records receive the same target-category metadata shape as Pitt Ads, and
``unsplash_data.json`` is atomically replaced with its filtered subset. Pitt Ads
records are never deletion candidates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
import clip
import numpy as np
import torch


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHROMA_DIR = BASE_DIR / "chroma_db"
DEFAULT_UNSPLASH_DATA = BASE_DIR / "unsplash_data.json"
DEFAULT_BRIEFS = BASE_DIR / "briefs.json"
DEFAULT_OUTPUT_DIR = BASE_DIR / "datasets" / "unsplash_7groups_filter"
COLLECTION_NAME = "social_images"
FILTER_VERSION = "unsplash_7groups_v1"

CATEGORY_ORDER = [
    "food",
    "beverage",
    "cosmetics",
    "fashion",
    "travel",
    "education",
    "local_products",
]

CATEGORY_INFO = {
    "food": {"vi": "Thực phẩm", "brief_ids": range(1, 9)},
    "beverage": {"vi": "Đồ uống", "brief_ids": range(9, 16)},
    "cosmetics": {"vi": "Mỹ phẩm", "brief_ids": range(16, 23)},
    "fashion": {"vi": "Thời trang", "brief_ids": range(23, 29)},
    "travel": {"vi": "Du lịch", "brief_ids": range(29, 35)},
    "education": {"vi": "Giáo dục", "brief_ids": range(35, 42)},
    "local_products": {"vi": "Sản phẩm địa phương", "brief_ids": range(42, 51)},
}

GENERAL_QUERIES = {
    "food": "professional advertising reference photo of prepared food, packaged food, ingredients, a meal or a restaurant dish",
    "beverage": "professional advertising reference photo of coffee, tea, juice, milk, water, beer or another bottled drink",
    "cosmetics": "professional beauty advertising reference photo of skincare, makeup, perfume, shampoo or cosmetic products",
    "fashion": "professional fashion advertising reference photo of clothing, shoes, bags, watches or accessories",
    "travel": "professional travel advertising reference photo of a destination, hotel, scenic journey, tour or outdoor experience",
    "education": "professional education advertising reference photo of students, learning, books, coding, a class or training workshop",
    "local_products": "professional advertising reference photo of a handmade local artisan product, traditional craft, pottery, weaving or regional specialty",
}

# These cues are intentionally narrower than the CLIP queries. They act as
# high-precision anchors, not a complete domain dictionary.
KEYWORD_CUES = {
    "food": {
        "food", "meal", "cuisine", "dish", "restaurant", "breakfast", "lunch",
        "dinner", "cooking", "baking", "bakery", "bread", "noodle", "ramen",
        "rice", "soup", "pizza", "burger", "sandwich", "cake", "dessert",
        "snack", "candy", "chocolate", "cookie", "ice cream", "fruit",
        "vegetable", "produce", "salad", "meat", "seafood", "spice", "sauce",
    },
    "beverage": {
        "beverage", "drink", "coffee", "espresso", "latte", "cappuccino", "tea",
        "bubble tea", "juice", "smoothie", "milk", "coconut water", "soda",
        "soft drink", "energy drink", "beer", "wine", "cocktail", "whiskey",
        "whisky", "liquor", "alcohol", "brewery",
    },
    "cosmetics": {
        "cosmetic", "cosmetics", "makeup", "lipstick", "lip balm", "skincare",
        "skin care", "sunscreen", "sunblock", "shampoo", "conditioner", "perfume",
        "fragrance", "serum", "toner", "moisturizer", "beauty product", "nail polish",
        "face cream", "facial mask",
    },
    "fashion": {
        "fashion", "clothing", "apparel", "garment", "outfit", "streetwear",
        "dress", "shirt", "t-shirt", "jacket", "coat", "sweater", "hoodie",
        "trousers", "pants", "jeans", "skirt", "swimwear", "bikini", "shoe",
        "shoes", "sneaker", "sneakers", "handbag", "tote bag", "watch",
        "wristwatch", "scarf", "silk", "textile",
    },
    "travel": {
        "travel", "tourism", "tourist", "vacation", "holiday", "destination",
        "resort", "hotel", "hostel", "homestay", "sightseeing", "road trip",
        "train journey", "travel photography", "travel destination", "tour guide",
    },
    "education": {
        "education", "educational", "school", "university", "college", "student",
        "teacher", "classroom", "learning", "study", "studying", "lesson", "course",
        "training", "workshop", "seminar", "curriculum", "graduation", "scholarship",
        "textbook", "coding class", "art class",
    },
    "local_products": {
        "handmade", "hand made", "handcrafted", "artisan", "artisanal", "craft",
        "craftsman", "craftswoman", "traditional craft", "heritage craft", "pottery",
        "ceramic", "ceramics", "weaving", "woven", "loom", "embroidery", "folk art",
        "wood carving", "lacquer", "small batch", "locally made", "regional specialty",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lọc ảnh Unsplash theo 7 nhóm đề tài")
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--unsplash-data", type=Path, default=DEFAULT_UNSPLASH_DATA)
    parser.add_argument("--briefs", type=Path, default=DEFAULT_BRIEFS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--per-brief", type=int, default=250)
    parser.add_argument("--per-category", type=int, default=600)
    parser.add_argument("--min-similarity", type=float, default=0.20)
    parser.add_argument("--travel-clip-rank", type=int, default=50)
    parser.add_argument("--travel-min-similarity", type=float, default=0.26)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--sample-size", type=int, default=25)
    parser.add_argument(
        "--apply-delete",
        action="store_true",
        help="Delete excluded Unsplash IDs and atomically filter unsplash_data.json",
    )
    return parser.parse_args()


def normalize_text(value: Any) -> str:
    text = str(value or "").casefold().replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip()


def contains_phrase(text: str, phrase: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])"
    return re.search(pattern, text) is not None


def metadata_matches(record: dict[str, Any]) -> dict[str, list[str]]:
    description = normalize_text(record.get("description"))
    matches: dict[str, list[str]] = {}
    for category in CATEGORY_ORDER:
        found = sorted(
            cue
            for cue in KEYWORD_CUES[category]
            if contains_phrase(description, cue)
        )
        # Disambiguate phrases that commonly describe something outside the
        # advertised object ("cotton candy sky", "rice field", "school of fish").
        if category == "food":
            if "cotton candy" in description:
                found = [cue for cue in found if cue != "candy"]
            if "rice field" in description:
                found = [cue for cue in found if cue != "rice"]
            if any(animal in description for animal in ("dog", "cat", "deer", "reindeer", "monkey")):
                found = [cue for cue in found if cue not in {"food", "meal"}]
        if category == "education" and "school of " in description:
            found = [cue for cue in found if cue != "school"]
        if category == "education" and "over the course" in description:
            found = [cue for cue in found if cue != "course"]
        if found:
            matches[category] = found
    return matches


def obvious_mismatch(record: dict[str, Any], category: str, cues: list[str]) -> str:
    """Return a conservative rejection reason for common Unsplash tag errors."""
    description = normalize_text(record.get("description"))
    tags = {normalize_text(tag) for tag in (record.get("tags") or []) if tag}
    animal_terms = {"animal", "wildlife", "pet", "canine", "feline", "bird", "insect"}
    animal_in_text = any(
        contains_phrase(description, term)
        for term in ("dog", "cat", "deer", "reindeer", "monkey", "horse", "bird", "fish")
    )

    if category in {"food", "fashion"} and (tags & animal_terms or animal_in_text):
        return "animal_or_pet_not_product"
    if category == "beverage":
        for phrase in ("tea light", "tealight", "coffee table", "coffee rock"):
            if phrase in description:
                return f"ambiguous_phrase:{phrase}"
    if category == "cosmetics" and cues == ["fragrance"]:
        if not any(word in description for word in ("bottle", "perfume", "cosmetic", "product")):
            return "fragrance_flower_not_cosmetic"
    if category == "travel":
        if tags & animal_terms or animal_in_text:
            return "animal_or_wildlife_not_destination"
        plant_terms = {"plant", "flower", "flora", "vegetation", "blossom", "petal"}
        scene_terms = {
            "landscape", "mountain", "beach", "forest", "city", "architecture",
            "road", "travel", "scenery", "ocean", "sea", "lake", "river", "cave",
        }
        close_view = any(word in description for word in ("close-up", "closeup", "macro"))
        if close_view and tags & plant_terms:
            return "plant_closeup_not_destination"
        if tags & plant_terms and not tags & scene_terms:
            return "isolated_plant_not_destination"
    return ""


def category_for_brief(brief_id: int) -> str:
    for category, info in CATEGORY_INFO.items():
        if brief_id in info["brief_ids"]:
            return category
    raise ValueError(f"Brief {brief_id} nằm ngoài 7 nhóm")


def build_queries(briefs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    queries: list[dict[str, Any]] = []
    brief_ids = {int(brief["id"]) for brief in briefs}
    if brief_ids != set(range(1, 51)):
        raise ValueError("briefs.json phải chứa đúng brief ID 1-50")
    for brief in sorted(briefs, key=lambda row: int(row["id"])):
        brief_id = int(brief["id"])
        query = str(brief.get("search_query") or "").strip()
        if not query:
            raise ValueError(f"Brief {brief_id} thiếu search_query")
        queries.append(
            {
                "name": f"brief_{brief_id:02d}",
                "category": category_for_brief(brief_id),
                "text": query,
                "top_k_kind": "brief",
            }
        )
    for category in CATEGORY_ORDER:
        queries.append(
            {
                "name": f"category_{category}",
                "category": category,
                "text": GENERAL_QUERIES[category],
                "top_k_kind": "category",
            }
        )
    return queries


def load_unsplash_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError(f"{path} không phải JSON array")
    ids = [str(record.get("id") or "") for record in records]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("Unsplash source có ID rỗng hoặc trùng")
    return records


def load_chroma_unsplash(
    collection: Any,
    source_records: list[dict[str, Any]],
    batch_size: int,
) -> tuple[list[str], np.ndarray, dict[str, dict[str, Any]], list[str]]:
    requested_ids = [str(record["id"]) for record in source_records]
    vectors: dict[str, np.ndarray] = {}
    metadatas: dict[str, dict[str, Any]] = {}
    for start in range(0, len(requested_ids), batch_size):
        batch_ids = requested_ids[start : start + batch_size]
        result = collection.get(ids=batch_ids, include=["embeddings", "metadatas"])
        embeddings = result.get("embeddings")
        if embeddings is None:
            embeddings = []
        for image_id, embedding, metadata in zip(
            result["ids"], embeddings, result["metadatas"]
        ):
            source = (metadata or {}).get("source", "unsplash")
            if source != "unsplash":
                raise RuntimeError(f"ID nguồn Unsplash bị trùng với nguồn {source}: {image_id}")
            vector = np.asarray(embedding, dtype=np.float32)
            norm = float(np.linalg.norm(vector))
            if norm <= 0:
                raise RuntimeError(f"Embedding rỗng: {image_id}")
            vectors[image_id] = vector / norm
            metadatas[image_id] = dict(metadata or {})
        print(
            f"Đọc embedding Unsplash: {min(start + batch_size, len(requested_ids)):,}/{len(requested_ids):,}",
            end="\r",
            flush=True,
        )
    present_ids = [image_id for image_id in requested_ids if image_id in vectors]
    missing_ids = [image_id for image_id in requested_ids if image_id not in vectors]
    matrix = np.stack([vectors[image_id] for image_id in present_ids])
    print(f"Đã đọc {len(present_ids):,} embedding; thiếu {len(missing_ids):,}." + " " * 30)
    return present_ids, matrix, metadatas, missing_ids


def encode_queries(queries: list[dict[str, Any]]) -> np.ndarray:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Nạp CLIP ViT-B/32 trên {device}...")
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()
    texts = [query["text"] for query in queries]
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), 32):
            tokens = clip.tokenize(texts[start : start + 32]).to(device)
            encoded = model.encode_text(tokens)
            encoded = encoded / encoded.norm(dim=-1, keepdim=True)
            chunks.append(encoded.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def ranked_query_matches(
    scores: np.ndarray,
    queries: list[dict[str, Any]],
    per_brief: int,
    per_category: int,
    min_similarity: float,
) -> tuple[
    dict[int, list[int]],
    dict[int, int],
    dict[int, dict[str, int]],
    list[dict[str, Any]],
]:
    image_query_matches: dict[int, list[int]] = defaultdict(list)
    rank_by_pair: dict[tuple[int, int], int] = {}
    query_stats: list[dict[str, Any]] = []
    for query_index, query in enumerate(queries):
        top_k = per_brief if query["top_k_kind"] == "brief" else per_category
        top_k = min(top_k, scores.shape[0])
        column = scores[:, query_index]
        candidate_indices = np.argpartition(column, -top_k)[-top_k:]
        ordered = candidate_indices[np.argsort(column[candidate_indices])[::-1]]
        accepted = [int(index) for index in ordered if float(column[index]) >= min_similarity]
        for rank, image_index in enumerate(accepted, start=1):
            image_query_matches[image_index].append(query_index)
            rank_by_pair[(image_index, query_index)] = rank
        query_stats.append(
            {
                "name": query["name"],
                "category": query["category"],
                "requested_top_k": top_k,
                "retained": len(accepted),
                "best_similarity": round(float(column[ordered[0]]), 6),
                "cutoff_similarity": round(float(column[accepted[-1]]), 6) if accepted else None,
            }
        )
    best_rank = {
        image_index: min(rank_by_pair[(image_index, query_index)] for query_index in matches)
        for image_index, matches in image_query_matches.items()
    }
    category_best_rank: dict[int, dict[str, int]] = {}
    for image_index, matches in image_query_matches.items():
        by_category: dict[str, int] = {}
        for query_index in matches:
            category = queries[query_index]["category"]
            rank = rank_by_pair[(image_index, query_index)]
            by_category[category] = min(rank, by_category.get(category, rank))
        category_best_rank[image_index] = by_category
    return image_query_matches, best_rank, category_best_rank, query_stats


def classify(
    records_by_id: dict[str, dict[str, Any]],
    present_ids: list[str],
    scores: np.ndarray,
    queries: list[dict[str, Any]],
    query_matches: dict[int, list[int]],
    best_rank: dict[int, int],
    category_best_rank: dict[int, dict[str, int]],
    travel_clip_rank: int,
    travel_min_similarity: float,
) -> list[dict[str, Any]]:
    query_indices_by_category: dict[str, list[int]] = defaultdict(list)
    for index, query in enumerate(queries):
        query_indices_by_category[query["category"]].append(index)

    decisions: list[dict[str, Any]] = []
    for image_index, image_id in enumerate(present_ids):
        record = records_by_id[image_id]
        keyword_matches = metadata_matches(record)
        matched_query_indices = query_matches.get(image_index, [])
        query_categories = {queries[index]["category"] for index in matched_query_indices}
        category_scores = {
            category: float(scores[image_index, query_indices_by_category[category]].max())
            for category in CATEGORY_ORDER
        }
        ranks = category_best_rank.get(image_index, {})
        # High-precision policy: product/service domains require agreement
        # between a phrase in the human/AI description and CLIP retrieval. The
        # travel domain additionally accepts only very high-ranked CLIP scenes,
        # because scenic destinations often have descriptions without the word
        # "travel".
        kept_categories: set[str] = set()
        exclusion_reasons: dict[str, str] = {}
        for category in set(keyword_matches) & query_categories:
            mismatch = obvious_mismatch(record, category, keyword_matches[category])
            if mismatch:
                exclusion_reasons[category] = mismatch
            else:
                kept_categories.add(category)
        if (
            ranks.get("travel", travel_clip_rank + 1) <= travel_clip_rank
            and category_scores["travel"] >= travel_min_similarity
        ):
            mismatch = obvious_mismatch(record, "travel", keyword_matches.get("travel", []))
            if mismatch:
                exclusion_reasons["travel"] = mismatch
            else:
                kept_categories.add("travel")
        labels = [category for category in CATEGORY_ORDER if category in kept_categories]
        retained = bool(labels)
        if retained:
            primary = max(labels, key=lambda category: category_scores[category])
        else:
            primary = ""

        label_methods: dict[str, str] = {}
        for category in labels:
            has_keyword = category in keyword_matches
            if has_keyword:
                method = "unsplash_description_keyword_plus_clip_top_k"
            else:
                method = "unsplash_clip_travel_high_rank"
            label_methods[category] = method

        best_query_index = int(np.argmax(scores[image_index]))
        decisions.append(
            {
                "id": image_id,
                "retained": retained,
                "target_categories": labels,
                "target_category_labels_vi": [CATEGORY_INFO[label]["vi"] for label in labels],
                "primary_target_category": primary,
                "primary_target_category_vi": CATEGORY_INFO[primary]["vi"] if primary else "",
                "label_method": label_methods.get(primary, ""),
                "label_methods": label_methods,
                "keyword_matches": keyword_matches,
                "exclusion_reasons": exclusion_reasons,
                "clip_query_match_count": len(matched_query_indices),
                "best_query_rank": best_rank.get(image_index),
                "category_best_query_ranks": ranks,
                "best_query": queries[best_query_index]["name"],
                "best_query_text": queries[best_query_index]["text"],
                "best_similarity": round(float(scores[image_index, best_query_index]), 6),
                "category_scores": {
                    category: round(category_scores[category], 6) for category in CATEGORY_ORDER
                },
                "description": str(record.get("description") or ""),
                "thumb": str(record.get("thumb") or ""),
            }
        )
    return decisions


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def write_review_sample(
    path: Path,
    decisions: list[dict[str, Any]],
    sample_size: int,
) -> None:
    selected: list[tuple[str, dict[str, Any]]] = []
    retained = [row for row in decisions if row["retained"]]
    excluded = [row for row in decisions if not row["retained"]]
    for category in CATEGORY_ORDER:
        category_rows = [row for row in retained if row["primary_target_category"] == category]
        category_rows.sort(key=lambda row: (-row["best_similarity"], row["id"]))
        selected.extend((f"{category}:highest", row) for row in category_rows[:sample_size])
        selected.extend((f"{category}:boundary", row) for row in category_rows[-sample_size:])
    excluded.sort(key=lambda row: (-row["best_similarity"], row["id"]))
    selected.extend(("excluded:nearest", row) for row in excluded[: sample_size * 2])

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_stratum", "id", "retained", "primary_category", "all_categories",
                "best_similarity", "best_query_rank", "best_query", "description", "thumb",
            ]
        )
        for stratum, row in selected:
            writer.writerow(
                [
                    stratum,
                    row["id"],
                    row["retained"],
                    row["primary_target_category"],
                    "|".join(row["target_categories"]),
                    row["best_similarity"],
                    row["best_query_rank"],
                    row["best_query"],
                    row["description"],
                    row["thumb"],
                ]
            )


def build_stats(
    args: argparse.Namespace,
    decisions: list[dict[str, Any]],
    missing_ids: list[str],
    query_stats: list[dict[str, Any]],
    collection_total: int,
) -> dict[str, Any]:
    retained = [row for row in decisions if row["retained"]]
    excluded = [row for row in decisions if not row["retained"]]
    primary_counts = Counter(row["primary_target_category"] for row in retained)
    label_counts = Counter(label for row in retained for label in row["target_categories"])
    method_counts = Counter(row["label_method"] for row in retained)
    digest = hashlib.sha256("\n".join(sorted(row["id"] for row in excluded)).encode()).hexdigest()
    return {
        "filter_version": FILTER_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "apply_delete" if args.apply_delete else "dry_run",
        "parameters": {
            "per_brief": args.per_brief,
            "per_category": args.per_category,
            "min_similarity": args.min_similarity,
            "travel_clip_rank": args.travel_clip_rank,
            "travel_min_similarity": args.travel_min_similarity,
        },
        "before": {
            "collection_total": collection_total,
            "unsplash_source_rows": len(decisions) + len(missing_ids),
            "unsplash_in_chroma": len(decisions),
            "unsplash_missing_embedding": len(missing_ids),
        },
        "decision": {
            "retained_unsplash": len(retained),
            "excluded_unsplash_in_chroma": len(excluded),
            "excluded_source_rows_total": len(excluded) + len(missing_ids),
            "retention_rate": round(len(retained) / max(1, len(decisions)), 6),
            "primary_category_counts": dict(primary_counts),
            "all_label_counts": dict(label_counts),
            "primary_label_method_counts": dict(method_counts),
            "excluded_ids_sha256": digest,
        },
        "missing_ids": missing_ids,
        "query_cutoffs": query_stats,
    }


def enriched_unsplash_record(record: dict[str, Any], decision: dict[str, Any]) -> dict[str, Any]:
    output = dict(record)
    output.update(
        {
            "source": "unsplash",
            "target_categories": decision["target_categories"],
            "target_category_labels_vi": decision["target_category_labels_vi"],
            "primary_target_category": decision["primary_target_category"],
            "primary_target_category_vi": decision["primary_target_category_vi"],
            "label_method": decision["label_method"],
            "label_methods": decision["label_methods"],
            "unsplash_filter_version": FILTER_VERSION,
            "unsplash_filter_best_similarity": decision["best_similarity"],
            "unsplash_filter_best_query": decision["best_query"],
            "unsplash_filter_best_query_rank": decision["best_query_rank"] or 0,
            "unsplash_filter_keyword_matches": decision["keyword_matches"],
        }
    )
    return output


def chroma_metadata(
    existing: dict[str, Any],
    decision: dict[str, Any],
) -> dict[str, Any]:
    metadata = dict(existing)
    metadata.update(
        {
            "source": "unsplash",
            "target_categories": json.dumps(decision["target_categories"], ensure_ascii=False),
            "target_category_labels_vi": json.dumps(
                decision["target_category_labels_vi"], ensure_ascii=False
            ),
            "primary_target_category": decision["primary_target_category"],
            "primary_target_category_vi": decision["primary_target_category_vi"],
            "label_method": decision["label_method"],
            "label_methods": json.dumps(decision["label_methods"], ensure_ascii=False),
            "unsplash_filter_version": FILTER_VERSION,
            "unsplash_filter_best_similarity": float(decision["best_similarity"]),
            "unsplash_filter_best_query": decision["best_query"],
            "unsplash_filter_best_query_rank": int(decision["best_query_rank"] or 0),
            "unsplash_filter_keyword_matches": json.dumps(
                decision["keyword_matches"], ensure_ascii=False
            ),
        }
    )
    return metadata


def apply_destructive_filter(
    args: argparse.Namespace,
    collection: Any,
    source_records: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    existing_metadatas: dict[str, dict[str, Any]],
    missing_ids: list[str],
    stats: dict[str, Any],
) -> None:
    total_before = collection.count()
    expected_before = stats["before"]["collection_total"]
    if total_before != expected_before:
        raise RuntimeError(
            f"Collection đã đổi trong lúc phân loại: trước {expected_before}, hiện {total_before}"
        )

    retained = [row for row in decisions if row["retained"]]
    excluded_ids = [row["id"] for row in decisions if not row["retained"]]
    retained_ids = {row["id"] for row in retained}
    if retained_ids & set(excluded_ids):
        raise RuntimeError("Một ID vừa nằm trong retained vừa nằm trong excluded")
    if any(image_id.startswith("pitt_ads:") for image_id in excluded_ids):
        raise RuntimeError("Safety stop: deletion list chứa ID Pitt Ads")

    print(f"Cập nhật metadata cho {len(retained):,} ảnh Unsplash được giữ...")
    for start in range(0, len(retained), args.batch_size):
        batch = retained[start : start + args.batch_size]
        ids = [row["id"] for row in batch]
        metadatas = [chroma_metadata(existing_metadatas[row["id"]], row) for row in batch]
        collection.update(ids=ids, metadatas=metadatas)

    print(f"Xóa chính xác {len(excluded_ids):,} ID Unsplash không liên quan...")
    for start in range(0, len(excluded_ids), args.batch_size):
        batch_ids = excluded_ids[start : start + args.batch_size]
        if not batch_ids:
            raise RuntimeError("Safety stop: deletion batch rỗng")
        collection.delete(ids=batch_ids)
        print(
            f"Đã xóa {min(start + args.batch_size, len(excluded_ids)):,}/{len(excluded_ids):,}",
            end="\r",
            flush=True,
        )
    print()

    expected_after = total_before - len(excluded_ids)
    total_after = collection.count()
    if total_after != expected_after:
        raise RuntimeError(f"Sai tổng sau xóa: kỳ vọng {expected_after}, nhận {total_after}")

    # Rewrite the recoverable source manifest only after Chroma deletion succeeds.
    decision_by_id = {row["id"]: row for row in retained}
    filtered_source = [
        enriched_unsplash_record(record, decision_by_id[record["id"]])
        for record in source_records
        if record["id"] in retained_ids
    ]
    if len(filtered_source) != len(retained_ids):
        raise RuntimeError("Filtered source count không khớp retained IDs")
    temporary = args.unsplash_data.with_suffix(args.unsplash_data.suffix + ".filtered.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(filtered_source, handle, ensure_ascii=False, indent=2)
    parsed_back = json.loads(temporary.read_text(encoding="utf-8"))
    if len(parsed_back) != len(retained_ids):
        raise RuntimeError("Safety stop: file Unsplash tạm không qua kiểm tra số lượng")
    os.replace(temporary, args.unsplash_data)

    pitt_count = total_after - len(retained_ids)
    if pitt_count != 26_161:
        raise RuntimeError(f"Safety stop: Pitt Ads count sau lọc là {pitt_count}, cần 26,161")

    stats["after"] = {
        "collection_total": total_after,
        "unsplash_retained": len(retained_ids),
        "pitt_ads_unchanged": pitt_count,
        "unsplash_data_rows": len(filtered_source),
    }
    stats["deletion"] = {
        "applied_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "deleted_unsplash_ids": len(excluded_ids),
        "source_rows_missing_embedding_removed": len(missing_ids),
        "receipt": "excluded ID set is recorded in manifest.jsonl and hashed in stats.json",
    }


def main() -> None:
    args = parse_args()
    if args.per_brief < 1 or args.per_category < 1:
        raise ValueError("--per-brief và --per-category phải >= 1")
    if not 0.0 <= args.min_similarity <= 1.0:
        raise ValueError("--min-similarity phải nằm trong [0,1]")
    if args.travel_clip_rank < 1:
        raise ValueError("--travel-clip-rank phải >= 1")
    if not 0.0 <= args.travel_min_similarity <= 1.0:
        raise ValueError("--travel-min-similarity phải nằm trong [0,1]")

    started = time.perf_counter()
    source_records = load_unsplash_records(args.unsplash_data)
    records_by_id = {str(record["id"]): record for record in source_records}
    briefs = json.loads(args.briefs.read_text(encoding="utf-8"))
    queries = build_queries(briefs)

    client = chromadb.PersistentClient(path=str(args.chroma_dir.resolve()))
    collection = client.get_collection(args.collection)
    collection_total = collection.count()
    present_ids, image_matrix, existing_metadatas, missing_ids = load_chroma_unsplash(
        collection, source_records, args.batch_size
    )
    text_matrix = encode_queries(queries)
    scores = image_matrix @ text_matrix.T
    query_matches, best_rank, category_best_rank, query_stats = ranked_query_matches(
        scores,
        queries,
        args.per_brief,
        args.per_category,
        args.min_similarity,
    )
    decisions = classify(
        records_by_id,
        present_ids,
        scores,
        queries,
        query_matches,
        best_rank,
        category_best_rank,
        args.travel_clip_rank,
        args.travel_min_similarity,
    )
    stats = build_stats(args, decisions, missing_ids, query_stats, collection_total)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "manifest.jsonl", decisions)
    write_json(args.output_dir / "stats.json", stats)
    write_review_sample(args.output_dir / "review_sample.csv", decisions, args.sample_size)

    decision = stats["decision"]
    print("\nKết quả phân loại:")
    print(f"  Unsplash trong ChromaDB: {stats['before']['unsplash_in_chroma']:,}")
    print(f"  Giữ lại: {decision['retained_unsplash']:,}")
    print(f"  Loại: {decision['excluded_unsplash_in_chroma']:,}")
    print(f"  Nhóm chính: {decision['primary_category_counts']}")
    print(f"  Báo cáo: {args.output_dir}")

    if args.apply_delete:
        apply_destructive_filter(
            args,
            collection,
            source_records,
            decisions,
            existing_metadatas,
            missing_ids,
            stats,
        )
        write_json(args.output_dir / "stats.json", stats)
        print(f"Đã hoàn tất. Collection còn {collection.count():,} ảnh.")
    else:
        print("Dry-run hoàn tất; chưa sửa ChromaDB hoặc unsplash_data.json.")
        print("Sau khi QA, chạy lại với --apply-delete để xóa.")
    print(f"Thời gian: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nĐã dừng; không tiếp tục thao tác.", file=sys.stderr)
        raise SystemExit(130)
