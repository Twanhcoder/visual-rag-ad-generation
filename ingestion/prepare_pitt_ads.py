#!/usr/bin/env python3
"""Prepare a quality-controlled Pitt Ads corpus for the seven thesis domains.

The source is the Hugging Face mirror:
    creative-graphic-design/PittImageVideoAdsDataset (image_ads/train)

The script deliberately separates three concepts:
  1. ``pitt_topic``: official Pitt topic, resolved by majority vote.
  2. ``target_categories``: one or more of the seven thesis domains.
  3. ``primary_target_category``: the stratum used to build a balanced sample.

All seven thesis domains map to direct, official Pitt topics (see
DIRECT_TARGET_BY_TOPIC) except the education/cosmetics bridges below, which
require both an allowed source topic and an explicit textual cue.

Outputs (all under datasets/pitt_ads_hf by default):
  metadata/all_rows.jsonl       Raw HF rows without image bytes (restartable)
  selection_plan.json           Deterministic stratified selection before download
  images/<category>/*.jpg       Normalized reference images (max side 1600 px)
  thumbs/<category>/*.jpg       256 px thumbnails used for CLIP ingestion
  pitt_ads_data.json            Metadata compatible with ingestion/ingest.py
  pitt_ads_manifest.jsonl       Same records in streaming-friendly JSONL
  pitt_ads_stats.json           Counts, QA checks, provenance, and failures

Examples:
    # Metadata scan + selection report only
    python ingestion/prepare_pitt_ads.py --metadata-only

    # Build the final 20,000-image corpus
    python ingestion/prepare_pitt_ads.py --target-count 20000
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import math
import os
import random
import re
import statistics
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import requests
import pyarrow.parquet as pq
from PIL import Image, ImageColor, ImageOps, UnidentifiedImageError


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "datasets" / "pitt_ads_hf"

HF_DATASET = "creative-graphic-design/PittImageVideoAdsDataset"
HF_CONFIG = "image_ads"
HF_SPLIT = "train"
HF_REVISION = "6c9f2b5f1d5ddb362b27159539553d5a8f4cec7c"
HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
EXPECTED_ROWS = 64_454
EXPECTED_PARQUET_SHARDS = 131
PAGE_SIZE = 100  # Dataset Viewer API maximum.


# Official topic taxonomy from Pitt Ads Topics_List.txt. Topic 39 is the
# upstream loader's explicit fallback for unclear annotations.
PITT_TOPICS: dict[str, dict[str, str]] = {
    "1": {"name": "restaurant", "description": "Restaurants, cafe, fast food"},
    "2": {"name": "chocolate", "description": "Chocolate, cookies, candy, ice cream"},
    "3": {"name": "snacks", "description": "Chips, snacks, nuts, fruit, gum, cereal, yogurt, soups"},
    "4": {"name": "seasoning", "description": "Seasoning, condiments, ketchup"},
    "5": {"name": "pet_food", "description": "Pet food"},
    "6": {"name": "alcohol", "description": "Alcohol"},
    "7": {"name": "coffee_tea", "description": "Coffee, tea"},
    "8": {"name": "soft_drinks", "description": "Soda, juice, milk, energy drinks, water"},
    "9": {"name": "automotive", "description": "Cars, automobiles, parts, insurance, repair, fuel"},
    "10": {"name": "electronics", "description": "Computers, laptops, tablets, cellphones, TVs"},
    "11": {"name": "telecom", "description": "Phone, TV and internet service providers"},
    "12": {"name": "financial", "description": "Banks, credit cards, investment firms"},
    "13": {"name": "education", "description": "Universities, colleges, kindergarten, online degrees"},
    "14": {"name": "security_services", "description": "Security and safety services"},
    "15": {"name": "software", "description": "Software and online services"},
    "16": {"name": "other_services", "description": "Dating, tax, legal, religious, printing, catering and other services"},
    "17": {"name": "beauty", "description": "Beauty products and cosmetics"},
    "18": {"name": "healthcare", "description": "Healthcare and medications"},
    "19": {"name": "clothing", "description": "Clothing and accessories"},
    "20": {"name": "baby_products", "description": "Baby products"},
    "21": {"name": "games_toys", "description": "Games and toys"},
    "22": {"name": "cleaning", "description": "Cleaning products"},
    "23": {"name": "home_improvement", "description": "Home improvements, furniture and decoration"},
    "24": {"name": "home_appliances", "description": "Home appliances and cookware"},
    "25": {"name": "travel", "description": "Vacation and travel"},
    "26": {"name": "media_arts", "description": "Media and arts"},
    "27": {"name": "sports", "description": "Sports equipment and activities"},
    "28": {"name": "shopping", "description": "Department stores, drug stores and groceries"},
    "29": {"name": "gambling", "description": "Lotteries and casinos"},
    "30": {"name": "environment", "description": "Environment, nature, pollution and wildlife"},
    "31": {"name": "animal_rights", "description": "Animal rights and animal abuse"},
    "32": {"name": "human_rights", "description": "Human rights"},
    "33": {"name": "safety", "description": "Safety, safe driving and fire safety"},
    "34": {"name": "substance_abuse", "description": "Smoking and alcohol abuse"},
    "35": {"name": "domestic_violence", "description": "Domestic violence"},
    "36": {"name": "self_esteem", "description": "Self esteem and bullying"},
    "37": {"name": "political", "description": "Political candidates"},
    "38": {"name": "charities", "description": "Charities"},
    "39": {"name": "unclear", "description": "Unclear"},
}

PITT_SENTIMENTS = {
    "1": "active", "2": "afraid", "3": "alarmed", "4": "alert",
    "5": "amazed", "6": "amused", "7": "angry", "8": "calm",
    "9": "cheerful", "10": "confident", "11": "conscious",
    "12": "creative", "13": "disturbed", "14": "eager",
    "15": "educated", "16": "emotional", "17": "empathetic",
    "18": "fashionable", "19": "feminine", "20": "grateful",
    "21": "inspired", "22": "jealous", "23": "loving",
    "24": "manly", "25": "persuaded", "26": "pessimistic",
    "27": "proud", "28": "sad", "29": "thrifty", "30": "youthful",
}

CATEGORY_INFO = {
    "food": {"vi": "Thực phẩm", "brief_count": 8},
    "beverage": {"vi": "Đồ uống", "brief_count": 8},
    "cosmetics": {"vi": "Mỹ phẩm", "brief_count": 7},
    "fashion": {"vi": "Thời trang", "brief_count": 6},
    "travel": {"vi": "Du lịch", "brief_count": 6},
    "education": {"vi": "Giáo dục", "brief_count": 7},
    "electronics": {"vi": "Điện tử & phụ kiện công nghệ", "brief_count": 8},
}
CATEGORY_ORDER = list(CATEGORY_INFO)

DIRECT_TARGET_BY_TOPIC = {
    "1": "food", "2": "food", "3": "food", "4": "food",
    "6": "beverage", "7": "beverage", "8": "beverage",
    "17": "cosmetics",
    "19": "fashion",
    "25": "travel",
    "13": "education",
    "10": "electronics",
}

# Conservative bridges for briefs that Pitt's coarse official taxonomy cannot
# express directly. A bridge requires both an allowed source topic and an
# explicit textual cue from human annotations.
EDUCATION_BRIDGE_TOPICS = {"11", "12", "15", "16", "18", "21", "26", "28"}
EDUCATION_CUES = {
    "academy", "college", "course", "degree", "educat", "learn", "lesson",
    "school", "student", "study", "teach", "training", "tutorial", "university",
    "classroom", "curriculum", "scholarship", "tuition", "workshop", "seminar",
}
COSMETICS_BRIDGE_TOPICS = {"18"}
COSMETICS_CUES = {
    "beauty", "cosmetic", "skin", "skincare", "sun screen", "sunscreen",
    "shampoo", "lipstick", "makeup", "serum", "moisturizer", "beauty cream",
}


@dataclass(frozen=True)
class TopicVote:
    topic_id: str
    votes: int
    valid_votes: int
    confidence: float
    raw_values: list[str]


def clean_text(value: Any) -> str:
    text = html.unescape(str(value or ""))
    return re.sub(r"\s+", " ", text).strip()


def flatten_text(value: Any) -> list[str]:
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(flatten_text(item))
        return out
    if isinstance(value, dict):
        return [clean_text(value.get("label", ""))] if value.get("label") else []
    text = clean_text(value)
    return [text] if text else []


def majority_topic(raw_topics: list[Any]) -> TopicVote | None:
    raw_values = [clean_text(v) for v in (raw_topics or []) if clean_text(v)]
    numeric = [v for v in raw_values if v in PITT_TOPICS]
    if not numeric:
        return None
    counts = Counter(numeric)
    topic_id, votes = sorted(counts.items(), key=lambda item: (-item[1], int(item[0])))[0]
    return TopicVote(topic_id, votes, len(numeric), votes / len(numeric), raw_values)


def contains_any(text: str, cues: set[str]) -> bool:
    lowered = text.casefold()
    return any(cue in lowered for cue in cues)


def target_labels(topic_id: str, annotation_text: str) -> tuple[list[str], dict[str, str]]:
    labels: list[str] = []
    methods: dict[str, str] = {}
    direct = DIRECT_TARGET_BY_TOPIC.get(topic_id)
    if direct:
        labels.append(direct)
        methods[direct] = "official_topic_majority"

    if topic_id in EDUCATION_BRIDGE_TOPICS and contains_any(annotation_text, EDUCATION_CUES):
        if "education" not in labels:
            labels.append("education")
        methods["education"] = "official_topic_plus_keyword_proxy"

    if topic_id in COSMETICS_BRIDGE_TOPICS and contains_any(annotation_text, COSMETICS_CUES):
        if "cosmetics" not in labels:
            labels.append("cosmetics")
        methods["cosmetics"] = "official_topic_plus_keyword_proxy"

    return [c for c in CATEGORY_ORDER if c in labels], methods


def majority_labels(raw: Any, lookup: dict[str, str], max_labels: int = 5) -> list[str]:
    values = [v for v in flatten_text(raw) if v in lookup]
    counts = Counter(values)
    return [lookup[key] for key, _ in counts.most_common(max_labels)]


def annotation_text(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for field in ("qa_action", "qa_reason", "qa_combined_action_reason", "slogans", "symbols"):
        parts.extend(flatten_text(row.get(field)))
    return clean_text(". ".join(dict.fromkeys(parts)))


def representative_description(row: dict[str, Any], topic: TopicVote) -> str:
    actions = flatten_text(row.get("qa_action"))
    reasons = flatten_text(row.get("qa_reason"))
    combined = flatten_text(row.get("qa_combined_action_reason"))
    slogans = flatten_text(row.get("slogans"))
    if combined:
        return combined[0]
    if actions and reasons:
        return f"{actions[0]} {reasons[0]}"
    if actions:
        return actions[0]
    if slogans:
        return slogans[0]
    return PITT_TOPICS[topic.topic_id]["description"]


def row_quality(row: dict[str, Any], topic: TopicVote) -> float:
    image = row.get("image") or {}
    width, height = int(image.get("width") or 0), int(image.get("height") or 0)
    resolution_bonus = min(math.log2(max(width * height, 1)) / 24.0, 1.0)
    qa_bonus = min(len(flatten_text(row.get("qa_action"))) / 5.0, 1.0)
    metadata_bonus = min(
        (len(flatten_text(row.get("slogans"))) + len(flatten_text(row.get("symbols")))) / 5.0,
        1.0,
    )
    return 0.65 * topic.confidence + 0.15 * resolution_bonus + 0.15 * qa_bonus + 0.05 * metadata_bonus


def normalized_candidate(row: dict[str, Any], min_votes: int, min_agreement: float) -> dict[str, Any] | None:
    topic = majority_topic(row.get("topics") or [])
    if topic is None or topic.topic_id == "39":
        return None
    if topic.votes < min_votes or topic.confidence < min_agreement:
        return None

    image = row.get("image") or {}
    width, height = int(image.get("width") or 0), int(image.get("height") or 0)
    if min(width, height) < 256:
        return None

    text = annotation_text(row)
    labels, label_methods = target_labels(topic.topic_id, text)
    if not labels:
        return None

    topic_info = PITT_TOPICS[topic.topic_id]
    sentiment_names = majority_labels(row.get("sentiments"), PITT_SENTIMENTS)
    symbol_labels = list(dict.fromkeys(flatten_text(row.get("symbols"))))[:20]
    tags = list(dict.fromkeys([
        "advertising", "pitt ads", topic_info["name"], *labels,
        *sentiment_names, *[s.casefold() for s in symbol_labels],
    ]))

    return {
        "id": f"pitt_ads:{row['id']}",
        "hf_row_index": int(row["hf_row_index"]),
        "hf_image_url": (row.get("image") or {}).get("src") or "",
        "parquet_path": row.get("parquet_path") or "",
        "parquet_row_index": row.get("parquet_row_index"),
        "source_path": row.get("source_path") or "",
        "source_url": row.get("image_url") or "",
        "width": width,
        "height": height,
        "description": representative_description(row, topic),
        "tags": tags,
        "pitt_topic_id": topic.topic_id,
        "pitt_topic": topic_info["name"],
        "pitt_topic_description": topic_info["description"],
        "topic_votes": topic.votes,
        "topic_valid_votes": topic.valid_votes,
        "topic_confidence": round(topic.confidence, 4),
        "raw_topic_values": topic.raw_values,
        "target_categories": labels,
        "target_category_labels_vi": [CATEGORY_INFO[x]["vi"] for x in labels],
        "label_methods": label_methods,
        "sentiments": sentiment_names,
        "strategies_raw": row.get("strategies") or [],
        "symbols": row.get("symbols") or [],
        "qa_action": [clean_text(x) for x in (row.get("qa_action") or []) if clean_text(x)],
        "qa_reason": [clean_text(x) for x in (row.get("qa_reason") or []) if clean_text(x)],
        "qa_combined_action_reason": [clean_text(x) for x in (row.get("qa_combined_action_reason") or []) if clean_text(x)],
        "slogans": [clean_text(x) for x in (row.get("slogans") or []) if clean_text(x)],
        "annotation_text": text,
        "quality_score": round(row_quality(row, topic), 6),
    }


def request_json(url: str, params: dict[str, Any], retries: int = 10) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=(20, 90))
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                wait_seconds = float(retry_after) if retry_after and retry_after.isdigit() else min(15 * (attempt + 1), 120)
                time.sleep(wait_seconds + random.random() * 2)
                raise requests.HTTPError("HTTP 429")
            if response.status_code in {500, 502, 503, 504}:
                raise requests.HTTPError(f"HTTP {response.status_code}")
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries and "429" not in str(exc):
                time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"Failed request after {retries} attempts: {last_error}")


def fetch_page(offset: int, length: int) -> list[dict[str, Any]]:
    payload = request_json(
        HF_ROWS_ENDPOINT,
        {
            "dataset": HF_DATASET,
            "config": HF_CONFIG,
            "split": HF_SPLIT,
            "offset": offset,
            "length": length,
        },
    )
    rows = []
    for item in payload.get("rows", []):
        row = item["row"]
        row["hf_row_index"] = int(item["row_idx"])
        rows.append(row)
    return rows


def download_one_parquet(index: int, parquet_dir: Path) -> Path:
    """Tải một shard theo revision bất biến; file .part hỗ trợ resume bằng Range."""
    filename = f"train-{index:05d}-of-{EXPECTED_PARQUET_SHARDS:05d}.parquet"
    destination = parquet_dir / filename
    if destination.is_file():
        try:
            pq.ParquetFile(destination)
            return destination
        except Exception:
            # Không ghi đè file đích đáng ngờ; tiếp tục vào .part riêng.
            raise RuntimeError(f"Existing parquet is invalid: {destination}")

    part = destination.with_suffix(destination.suffix + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    if part.is_file():
        try:
            pq.ParquetFile(part)
            os.replace(part, destination)
            return destination
        except Exception:
            pass
    url = (
        f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{HF_REVISION}/"
        f"image_ads/{filename}?download=true"
    )
    last_error: Exception | None = None
    for attempt in range(6):
        existing = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                mode = "ab" if existing and response.status_code == 206 else "wb"
                with part.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            pq.ParquetFile(part)
            os.replace(part, destination)
            return destination
        except Exception as exc:
            last_error = exc
            if attempt < 5:
                time.sleep(min(2 ** attempt, 20) + random.random())
    raise RuntimeError(f"Parquet download failed after retries: {filename}: {last_error}")


def ensure_parquet_mirror(parquet_dir: Path, workers: int) -> list[Path]:
    """Tải đủ 131 shard của config image_ads, có resume và kiểm tra Parquet footer."""
    print(
        f"Ensuring {EXPECTED_PARQUET_SHARDS} immutable Parquet shards at {parquet_dir}...",
        flush=True,
    )
    completed: list[Path] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(download_one_parquet, index, parquet_dir): index
            for index in range(EXPECTED_PARQUET_SHARDS)
        }
        for future in as_completed(futures):
            completed.append(future.result())
            if len(completed) % 10 == 0 or len(completed) == EXPECTED_PARQUET_SHARDS:
                print(f"  parquet shards: {len(completed)}/{EXPECTED_PARQUET_SHARDS}", flush=True)
    return sorted(completed)


PARQUET_METADATA_COLUMNS = [
    "id", "source_path", "image_url", "qa_action", "qa_reason",
    "qa_combined_action_reason", "slogans", "topics", "sentiments",
    "strategies", "symbols",
]


def fetch_all_parquet_metadata(path: Path, parquet_files: list[Path], force: bool = False) -> list[dict[str, Any]]:
    """Đọc nhãn từ mirror local mà không nạp cột bytes ảnh 12,4 GB vào RAM."""
    if path.exists() and not force and count_jsonl(path) == EXPECTED_ROWS:
        print(f"Reusing complete metadata cache: {path}", flush=True)
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    global_index = 0
    with tmp.open("w", encoding="utf-8") as handle:
        for shard_index, parquet_path in enumerate(parquet_files, start=1):
            table = pq.read_table(parquet_path, columns=PARQUET_METADATA_COLUMNS)
            relative_path = str(parquet_path.relative_to(BASE_DIR))
            for local_index, row in enumerate(table.to_pylist()):
                row["hf_row_index"] = global_index
                row["parquet_path"] = relative_path
                row["parquet_row_index"] = local_index
                # Kích thước thật được kiểm tra khi decode bytes đã chọn. Giá trị
                # này chỉ cho phép phase metadata không phải đọc cột ảnh khổng lồ.
                row["image"] = {"width": 256, "height": 256}
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                global_index += 1
            if shard_index % 10 == 0 or shard_index == len(parquet_files):
                print(f"  metadata shards: {shard_index}/{len(parquet_files)}", flush=True)
    if global_index != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} rows in Parquet mirror, got {global_index}")
    os.replace(tmp, path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def fetch_all_metadata(path: Path, workers: int, force: bool = False) -> list[dict[str, Any]]:
    if path.exists() and not force and count_jsonl(path) == EXPECTED_ROWS:
        print(f"Reusing complete metadata cache: {path}")
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    path.parent.mkdir(parents=True, exist_ok=True)
    pages_dir = path.parent / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    offsets = list(range(0, EXPECTED_ROWS, PAGE_SIZE))
    pages: dict[int, list[dict[str, Any]]] = {}

    # Mỗi page được cache riêng ngay khi tải xong. Đây là checkpoint thật sự:
    # 429/mất mạng/CTRL-C không làm mất các page đã hoàn thành.
    if not force:
        for offset in offsets:
            page_path = pages_dir / f"{offset:06d}.json"
            expected = min(PAGE_SIZE, EXPECTED_ROWS - offset)
            if not page_path.is_file():
                continue
            try:
                page = json.loads(page_path.read_text(encoding="utf-8"))
                indices = [row.get("hf_row_index") for row in page]
                if len(page) == expected and indices == list(range(offset, offset + expected)):
                    pages[offset] = page
            except (OSError, json.JSONDecodeError):
                pass

    missing_offsets = [offset for offset in offsets if offset not in pages]
    print(
        f"Fetching {EXPECTED_ROWS:,} metadata rows in {len(offsets)} pages "
        f"({len(pages)} cached, {len(missing_offsets)} missing)...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_offset = {
            pool.submit(fetch_page, offset, min(PAGE_SIZE, EXPECTED_ROWS - offset)): offset
            for offset in missing_offsets
        }
        completed = len(pages)
        for future in as_completed(future_to_offset):
            offset = future_to_offset[future]
            page = future.result()
            expected = min(PAGE_SIZE, EXPECTED_ROWS - offset)
            indices = [row.get("hf_row_index") for row in page]
            if len(page) != expected or indices != list(range(offset, offset + expected)):
                raise RuntimeError(f"Invalid metadata page at offset {offset}")
            pages[offset] = page
            write_json(pages_dir / f"{offset:06d}.json", page, indent=None)
            completed += 1
            if completed % 50 == 0 or completed == len(offsets):
                print(f"  metadata pages: {completed}/{len(offsets)}", flush=True)

    rows = [row for offset in sorted(pages) for row in pages[offset]]
    indices = [row["hf_row_index"] for row in rows]
    if len(rows) != EXPECTED_ROWS or indices != list(range(EXPECTED_ROWS)):
        raise RuntimeError(
            f"Metadata integrity check failed: expected contiguous {EXPECTED_ROWS} rows, got {len(rows)}"
        )

    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)
    return rows


def desired_quotas(target_count: int) -> dict[str, int]:
    total_briefs = sum(info["brief_count"] for info in CATEGORY_INFO.values())
    raw = {
        category: target_count * info["brief_count"] / total_briefs
        for category, info in CATEGORY_INFO.items()
    }
    quotas = {category: int(math.floor(value)) for category, value in raw.items()}
    remainder = target_count - sum(quotas.values())
    for category in sorted(CATEGORY_ORDER, key=lambda c: (-(raw[c] - quotas[c]), CATEGORY_ORDER.index(c))):
        if remainder <= 0:
            break
        quotas[category] += 1
        remainder -= 1
    return quotas


def deterministic_tiebreak(candidate: dict[str, Any], seed: int) -> str:
    return hashlib.sha1(f"{seed}:{candidate['id']}".encode()).hexdigest()


def build_selection(
    candidates: list[dict[str, Any]], target_count: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    quotas = desired_quotas(target_count)
    by_category: dict[str, list[dict[str, Any]]] = {}
    for category in CATEGORY_ORDER:
        rows = [c for c in candidates if category in c["target_categories"]]
        rows.sort(key=lambda c: (-c["quality_score"], deterministic_tiebreak(c, seed)))
        by_category[category] = rows

    selected: dict[str, dict[str, Any]] = {}
    primary_counts = Counter()
    cursors = Counter()

    # Scarce domains pick first; this prevents food and beverages from consuming
    # the multi-label local-product/education proxies before those strata do.
    scarce_first = sorted(CATEGORY_ORDER, key=lambda c: len(by_category[c]))
    for category in scarce_first:
        while primary_counts[category] < quotas[category]:
            rows = by_category[category]
            while cursors[category] < len(rows) and rows[cursors[category]]["id"] in selected:
                cursors[category] += 1
            if cursors[category] >= len(rows):
                break
            item = dict(rows[cursors[category]])
            cursors[category] += 1
            item["primary_target_category"] = category
            item["primary_target_category_vi"] = CATEGORY_INFO[category]["vi"]
            item["label_method"] = item["label_methods"][category]
            selected[item["id"]] = item
            primary_counts[category] += 1

    # Redistribute any unfillable quota to the best remaining relevant images.
    remaining = [c for c in candidates if c["id"] not in selected]
    remaining.sort(key=lambda c: (-c["quality_score"], deterministic_tiebreak(c, seed)))
    for candidate in remaining:
        if len(selected) >= target_count:
            break
        category = min(
            candidate["target_categories"],
            key=lambda c: (primary_counts[c] / max(quotas[c], 1), primary_counts[c], CATEGORY_ORDER.index(c)),
        )
        item = dict(candidate)
        item["primary_target_category"] = category
        item["primary_target_category_vi"] = CATEGORY_INFO[category]["vi"]
        item["label_method"] = item["label_methods"][category]
        selected[item["id"]] = item
        primary_counts[category] += 1

    chosen = list(selected.values())
    chosen.sort(key=lambda c: (CATEGORY_ORDER.index(c["primary_target_category"]), -c["quality_score"], c["id"]))
    reserves = [c for c in remaining if c["id"] not in selected]
    return chosen, reserves, dict(primary_counts)


CSS_COLORS: list[tuple[str, tuple[int, int, int]]] = []
for _name, _hex in ImageColor.colormap.items():
    try:
        _rgb = ImageColor.getrgb(_hex)
        if len(_rgb) >= 3:
            CSS_COLORS.append((_name, tuple(_rgb[:3])))
    except ValueError:
        pass


def nearest_color_name(rgb: tuple[int, int, int]) -> str:
    return min(
        CSS_COLORS,
        key=lambda item: sum((int(a) - int(b)) ** 2 for a, b in zip(rgb, item[1])),
    )[0]


def color_profile(image: Image.Image, colors: int = 8) -> list[dict[str, Any]]:
    sample = image.copy()
    sample.thumbnail((256, 256), Image.Resampling.LANCZOS)
    quantized = sample.convert("RGB").quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    palette = quantized.getpalette() or []
    counts = quantized.getcolors(maxcolors=256) or []
    total = sum(count for count, _ in counts) or 1
    profile = []
    for count, index in sorted(counts, reverse=True):
        rgb = tuple(palette[index * 3:index * 3 + 3])
        if len(rgb) != 3:
            continue
        profile.append({
            "hex": "{:02x}{:02x}{:02x}".format(*rgb),
            "name": nearest_color_name(rgb),
            "coverage": round(count / total, 6),
        })
    return profile


def fetch_image_bytes(candidate: dict[str, Any], retries: int = 5) -> bytes:
    urls = [candidate.get("hf_image_url"), candidate.get("source_url")]
    last_error: Exception | None = None
    for url in [u for u in urls if u]:
        for attempt in range(retries):
            try:
                response = requests.get(url, timeout=(20, 120))
                if response.status_code in {429, 500, 502, 503, 504}:
                    raise requests.HTTPError(f"HTTP {response.status_code}")
                response.raise_for_status()
                return response.content
            except Exception as exc:
                last_error = exc
                if attempt + 1 < retries:
                    time.sleep(min(2 ** attempt, 10))
    # URL ``image.src`` của Dataset Viewer có chữ ký và có thể hết hạn nếu lần
    # tải ảnh diễn ra lâu sau lần quét metadata. Làm mới đúng một row rồi thử lại
    # giúp corpus có thể tiếp tục mà không phải quét lại toàn bộ 64k rows.
    try:
        fresh_rows = fetch_page(int(candidate["hf_row_index"]), 1)
        fresh_url = (fresh_rows[0].get("image") or {}).get("src") if fresh_rows else None
        if fresh_url and fresh_url not in urls:
            response = requests.get(fresh_url, timeout=(20, 120))
            response.raise_for_status()
            return response.content
    except Exception as exc:
        last_error = exc
    raise RuntimeError(f"Image download failed: {last_error}")


def normalize_image(raw: bytes, max_side: int) -> tuple[bytes, bytes, int, int, list[dict[str, Any]]]:
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            opened.load()
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise RuntimeError(f"Invalid image: {exc}") from exc

    if min(image.size) < 256:
        raise RuntimeError(f"Image too small: {image.size[0]}x{image.size[1]}")
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    colors = color_profile(image)
    full_buffer = io.BytesIO()
    image.save(full_buffer, format="JPEG", quality=90, optimize=True, progressive=True)

    thumb = image.copy()
    thumb.thumbnail((256, 256), Image.Resampling.LANCZOS)
    thumb_buffer = io.BytesIO()
    thumb.save(thumb_buffer, format="JPEG", quality=85, optimize=True, progressive=True)
    return full_buffer.getvalue(), thumb_buffer.getvalue(), image.width, image.height, colors


def atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(content)
    os.replace(tmp, path)


def inspect_existing_image(
    image_path: Path, thumb_path: Path,
) -> tuple[bytes, int, int, list[dict[str, Any]]] | None:
    """Đọc lại ảnh đã hoàn tất để resume an toàn sau một lần chạy bị ngắt."""
    if not image_path.is_file():
        return None
    try:
        raw = image_path.read_bytes()
        with Image.open(io.BytesIO(raw)) as opened:
            opened.load()
            image = opened.convert("RGB")
        if min(image.size) < 256:
            return None
        if not thumb_path.is_file():
            thumb = image.copy()
            thumb.thumbnail((256, 256), Image.Resampling.LANCZOS)
            thumb_buffer = io.BytesIO()
            thumb.save(thumb_buffer, format="JPEG", quality=85, optimize=True, progressive=True)
            atomic_write_bytes(thumb_path, thumb_buffer.getvalue())
        return raw, image.width, image.height, color_profile(image)
    except (OSError, UnidentifiedImageError):
        return None


def write_json(path: Path, data: Any, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=indent)
    os.replace(tmp, path)


def portable_path(path: Path) -> str:
    """Dùng path tương đối trong project; giữ absolute nếu user chọn output ngoài project."""
    try:
        return str(path.relative_to(BASE_DIR))
    except ValueError:
        return str(path)


def prepare_one_image(
    candidate: dict[str, Any], output_dir: Path, max_side: int,
    seen_hashes: set[str], hash_lock: threading.Lock, raw_override: bytes | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    category = candidate["primary_target_category"]
    stem = f"pitt_{candidate['hf_row_index']:05d}_{Path(candidate['source_path']).stem}"
    image_path = output_dir / "images" / category / f"{stem}.jpg"
    thumb_path = output_dir / "thumbs" / category / f"{stem}.jpg"
    try:
        existing = inspect_existing_image(image_path, thumb_path)
        if existing:
            full, width, height, colors = existing
        else:
            raw = raw_override if raw_override is not None else fetch_image_bytes(candidate)
            full, thumb, width, height, colors = normalize_image(raw, max_side=max_side)
        digest = hashlib.sha256(full).hexdigest()
        with hash_lock:
            if digest in seen_hashes:
                return None, "exact_duplicate"
            seen_hashes.add(digest)
        if not existing:
            atomic_write_bytes(image_path, full)
            atomic_write_bytes(thumb_path, thumb)
    except Exception as exc:
        return None, str(exc)

    record = dict(candidate)
    record.update({
        "source": "pitt_ads",
        "dataset_repo": HF_DATASET,
        "dataset_revision": HF_REVISION,
        "url": candidate["source_url"],
        "thumb": portable_path(thumb_path),
        "local_path": portable_path(image_path),
        "thumb_local_path": portable_path(thumb_path),
        "width": width,
        "height": height,
        "likes": 0,
        "exif": {},
        "colors": colors,
        "sha256": digest,
        "source_shard": candidate.get("parquet_path") or "",
        "source_shard_row": candidate.get("parquet_row_index"),
        "text": clean_text(". ".join([
            candidate["description"],
            candidate["pitt_topic_description"],
            ", ".join(candidate["target_category_labels_vi"]),
            ", ".join(candidate["tags"]),
        ])),
    })
    record.pop("hf_image_url", None)  # expiring signed URL must not enter the permanent manifest
    record.pop("parquet_path", None)
    record.pop("parquet_row_index", None)
    return record, None


def build_stats(
    raw_rows: list[dict[str, Any]], candidates: list[dict[str, Any]],
    selected: list[dict[str, Any]], records: list[dict[str, Any]],
    failures: list[dict[str, Any]], quotas: dict[str, int],
    min_votes: int, min_agreement: float, target_count: int,
) -> dict[str, Any]:
    return {
        "source": {
            "dataset": HF_DATASET,
            "config": HF_CONFIG,
            "split": HF_SPLIT,
            "revision": HF_REVISION,
            "license": "unknown; academic use requires independent review",
            "retrieved_at_unix": int(time.time()),
        },
        "quality_policy": {
            "minimum_numeric_topic_votes": min_votes,
            "minimum_topic_agreement": min_agreement,
            "minimum_image_dimension": 256,
            "deduplication": "SHA-256 of normalized JPEG",
        },
        "counts": {
            "raw_rows": len(raw_rows),
            "eligible_candidates": len(candidates),
            "selection_plan": len(selected),
            "downloaded_unique_images": len(records),
            "failures_or_duplicates": len(failures),
            "target_count": target_count,
        },
        "desired_primary_quotas": quotas,
        "eligible_by_target_category": {
            category: sum(category in row["target_categories"] for row in candidates)
            for category in CATEGORY_ORDER
        },
        "selected_by_primary_category": dict(Counter(row["primary_target_category"] for row in selected)),
        "downloaded_by_primary_category": dict(Counter(row["primary_target_category"] for row in records)),
        "downloaded_by_pitt_topic": dict(Counter(row["pitt_topic"] for row in records).most_common()),
        "label_method_counts": dict(Counter(row["label_method"] for row in records)),
        "topic_confidence": {
            "min": min((row["topic_confidence"] for row in records), default=None),
            "mean": round(statistics.fmean(row["topic_confidence"] for row in records), 4) if records else None,
            "max": max((row["topic_confidence"] for row in records), default=None),
        },
        "failure_reasons": dict(Counter(item["error"] for item in failures).most_common()),
        "failures": failures[:500],
    }


def build_all_label_audit(
    rows: list[dict[str, Any]], min_votes: int, min_agreement: float,
) -> list[dict[str, Any]]:
    """Gắn provenance/topic/status cho đủ 64.454 rows, kể cả ngoài 7 nhóm."""
    audit: list[dict[str, Any]] = []
    for row in rows:
        topic = majority_topic(row.get("topics") or [])
        text = annotation_text(row)
        labels: list[str] = []
        methods: dict[str, str] = {}
        status = "no_valid_numeric_topic"
        if topic:
            labels, methods = target_labels(topic.topic_id, text)
            if topic.topic_id == "39":
                status = "unclear_topic"
            elif topic.votes < min_votes:
                status = "insufficient_topic_votes"
            elif topic.confidence < min_agreement:
                status = "low_topic_agreement"
            elif labels:
                status = "target_eligible_pending_image_validation"
            else:
                status = "out_of_scope"

        topic_info = PITT_TOPICS.get(topic.topic_id) if topic else None
        audit.append({
            "id": f"pitt_ads:{row['id']}",
            "hf_row_index": int(row["hf_row_index"]),
            "source_path": row.get("source_path") or "",
            "source_url": row.get("image_url") or "",
            "source_shard": row.get("parquet_path") or "",
            "source_shard_row": row.get("parquet_row_index"),
            "pitt_topic_id": topic.topic_id if topic else None,
            "pitt_topic": topic_info["name"] if topic_info else None,
            "topic_votes": topic.votes if topic else 0,
            "topic_valid_votes": topic.valid_votes if topic else 0,
            "topic_confidence": round(topic.confidence, 4) if topic else 0.0,
            "raw_topic_values": topic.raw_values if topic else [],
            "target_categories": labels,
            "target_category_labels_vi": [CATEGORY_INFO[x]["vi"] for x in labels],
            "label_methods": methods,
            "label_status": status,
        })
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--target-count", type=int, default=20_000,
        help="Số ảnh target; dùng 0 để lấy toàn bộ candidate đủ điều kiện",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--metadata-workers", type=int, default=2)
    parser.add_argument("--parquet-workers", type=int, default=3)
    parser.add_argument("--download-workers", type=int, default=12)
    parser.add_argument("--min-topic-votes", type=int, default=3)
    parser.add_argument("--min-topic-agreement", type=float, default=0.60)
    parser.add_argument("--max-side", type=int, default=1600)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--force-metadata-refresh", action="store_true")
    parser.add_argument(
        "--source-mode", choices=["parquet", "viewer"], default="parquet",
        help="parquet = stable full mirror (recommended); viewer = Dataset Viewer API",
    )
    args = parser.parse_args()
    take_all_eligible = args.target_count == 0

    if args.target_count < 0:
        raise ValueError("--target-count must be >= 0")
    if not 0.5 <= args.min_topic_agreement <= 1.0:
        raise ValueError("--min-topic-agreement must be in [0.5, 1.0]")

    output_dir = args.output_dir.resolve()
    metadata_path = output_dir / "metadata" / "all_rows.jsonl"
    if args.source_mode == "parquet":
        parquet_files = ensure_parquet_mirror(output_dir / "source_shards" / "image_ads", args.parquet_workers)
        rows = fetch_all_parquet_metadata(metadata_path, parquet_files, args.force_metadata_refresh)
    else:
        rows = fetch_all_metadata(metadata_path, args.metadata_workers, args.force_metadata_refresh)

    candidates = []
    for row in rows:
        candidate = normalized_candidate(row, args.min_topic_votes, args.min_topic_agreement)
        if candidate:
            candidates.append(candidate)
    target_count = args.target_count or len(candidates)
    if len(candidates) < target_count:
        raise RuntimeError(f"Only {len(candidates)} eligible candidates for target {target_count}")

    all_label_audit = build_all_label_audit(rows, args.min_topic_votes, args.min_topic_agreement)
    audit_path = output_dir / "pitt_ads_all_labels.jsonl"
    with audit_path.open("w", encoding="utf-8") as handle:
        for item in all_label_audit:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")

    selected, reserves, primary_counts = build_selection(candidates, target_count, args.seed)
    if len(selected) != target_count:
        raise RuntimeError(f"Selection produced {len(selected)} rows, expected {target_count}")

    quotas = desired_quotas(target_count)
    plan = {
        "dataset": HF_DATASET,
        "revision": HF_REVISION,
        "seed": args.seed,
        "target_count": target_count,
        "raw_mirror_rows": len(rows),
        "all_label_audit": portable_path(audit_path),
        "quality_thresholds": {
            "min_topic_votes": args.min_topic_votes,
            "min_topic_agreement": args.min_topic_agreement,
            "min_dimension": 256,
        },
        "desired_quotas": quotas,
        "actual_primary_counts": primary_counts,
        "eligible_counts": {
            category: sum(category in row["target_categories"] for row in candidates)
            for category in CATEGORY_ORDER
        },
        "selected": [{k: v for k, v in item.items() if k != "hf_image_url"} for item in selected],
    }
    write_json(output_dir / "selection_plan.json", plan)
    print("Eligible candidates:", len(candidates))
    print("Desired quotas:", quotas)
    print("Selection counts:", primary_counts)

    if args.metadata_only:
        stats = build_stats(
            rows, candidates, selected, [], [], quotas,
            args.min_topic_votes, args.min_topic_agreement, target_count,
        )
        # Không ghi đè thống kê download/QA cuối nếu corpus ảnh đã tồn tại.
        # Báo cáo metadata-only có file riêng để hai trạng thái không nhập nhằng.
        metadata_stats_name = (
            "pitt_ads_metadata_stats.json"
            if (output_dir / "pitt_ads_data.json").is_file()
            else "pitt_ads_stats.json"
        )
        write_json(output_dir / metadata_stats_name, stats)
        print("Metadata-only run complete.")
        return

    print(f"Downloading and validating {len(selected):,} selected images...")
    seen_hashes: set[str] = set()
    hash_lock = threading.Lock()
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    def run_batch(batch: list[dict[str, Any]]) -> None:
        def collect(futures: dict[Any, dict[str, Any]]) -> None:
            for future in as_completed(futures):
                item = futures[future]
                record, error = future.result()
                if record:
                    records.append(record)
                else:
                    failures.append({"id": item["id"], "hf_row_index": item["hf_row_index"], "error": error or "unknown"})
                done = len(records) + len(failures)
                if done % 500 == 0:
                    print(
                        f"  processed={done:,}, valid={len(records):,}, failed/duplicate={len(failures):,}",
                        flush=True,
                    )

        local_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        remote_items: list[dict[str, Any]] = []
        for item in batch:
            if item.get("parquet_path"):
                local_groups[item["parquet_path"]].append(item)
            else:
                remote_items.append(item)

        with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
            # Mỗi shard chỉ đọc cột image đúng một lần. Chờ xử lý xong shard
            # trước khi sang shard kế tiếp để RAM không giữ nhiều khối bytes.
            for relative_path, items in sorted(local_groups.items()):
                parquet_path = BASE_DIR / relative_path
                image_column = pq.read_table(parquet_path, columns=["image"])["image"]
                futures = {}
                for item in items:
                    image_cell = image_column[int(item["parquet_row_index"])].as_py() or {}
                    raw = image_cell.get("bytes")
                    if not raw:
                        failures.append({
                            "id": item["id"], "hf_row_index": item["hf_row_index"],
                            "error": "missing_image_bytes_in_parquet",
                        })
                        continue
                    futures[
                        pool.submit(
                            prepare_one_image, item, output_dir, args.max_side,
                            seen_hashes, hash_lock, raw,
                        )
                    ] = item
                collect(futures)

            if remote_items:
                futures = {
                    pool.submit(
                        prepare_one_image, item, output_dir, args.max_side,
                        seen_hashes, hash_lock,
                    ): item
                    for item in remote_items
                }
                collect(futures)

    run_batch(selected)

    # Fill any failed/corrupt/duplicate slots from deterministic reserves. The
    # reserve receives a primary category with the largest remaining deficit.
    reserve_index = 0
    while len(records) < target_count and reserve_index < len(reserves):
        needed = target_count - len(records)
        batch: list[dict[str, Any]] = []
        downloaded_counts = Counter(row["primary_target_category"] for row in records)
        while len(batch) < min(needed, 500) and reserve_index < len(reserves):
            candidate = dict(reserves[reserve_index])
            reserve_index += 1
            category = min(
                candidate["target_categories"],
                key=lambda c: (downloaded_counts[c] / max(quotas[c], 1), downloaded_counts[c]),
            )
            candidate["primary_target_category"] = category
            candidate["primary_target_category_vi"] = CATEGORY_INFO[category]["vi"]
            candidate["label_method"] = candidate["label_methods"][category]
            downloaded_counts[category] += 1
            batch.append(candidate)
        if batch:
            print(f"Filling {needed} missing slots from {len(batch)} reserves...")
            run_batch(batch)

    records.sort(key=lambda row: row["hf_row_index"])
    if len(records) > target_count:
        records = records[:target_count]

    manifest_path = output_dir / "pitt_ads_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    write_json(output_dir / "pitt_ads_data.json", records)

    stats = build_stats(
        rows, candidates, selected, records, failures, quotas,
        args.min_topic_votes, args.min_topic_agreement, target_count,
    )
    write_json(output_dir / "pitt_ads_stats.json", stats)

    print(f"Final valid unique images: {len(records):,}")
    print("Final category counts:", stats["downloaded_by_primary_category"])
    print("Manifest:", manifest_path)
    if len(records) != target_count and not take_all_eligible:
        raise RuntimeError(f"Corpus incomplete: {len(records)} valid images, target is {target_count}")
    if take_all_eligible and len(records) != target_count:
        print(
            f"Dropped {target_count - len(records):,} corrupt/duplicate candidates after image validation; "
            "all remaining eligible images are preserved."
        )


if __name__ == "__main__":
    main()
