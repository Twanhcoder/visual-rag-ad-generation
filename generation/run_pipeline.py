#!/usr/bin/env python3
"""
================================================================================
VAI TRÒ TRONG PIPELINE RAG: Bước "GENERATION" (sinh ảnh) — khâu cuối cùng.
================================================================================

Đây là khâu "G" trong RAG: thực sự SINH RA ảnh quảng cáo. File này đọc danh sách
job (outputs/prompts.json), rồi gửi từng job sang ComfyUI (phần mềm chạy SDXL)
qua HTTP API để render ảnh, cuối cùng thu ảnh về và ghi nhật ký thí nghiệm.

Hai loại "workflow" (sơ đồ xử lý) trong ComfyUI:
  - sdxl_text_only.json  : dùng cho M0 — chỉ có prompt text, KHÔNG ảnh tham chiếu.
  - sdxl_ip_adapter.json : dùng cho M1/M2/M3 — có thêm IP-Adapter để "tiêm" phong
    cách/màu sắc từ ẢNH THAM CHIẾU vào ảnh sinh ra. (Đây chính là chỗ phần
    Retrieval đưa kiến thức ngoài vào quá trình sinh — đúng tinh thần RAG.)

Cơ chế giao tiếp với ComfyUI (bất đồng bộ):
  gửi job -> nhận prompt_id -> hỏi /history liên tục đến khi xong -> lấy ảnh.

Đầu vào : outputs/prompts.json (từ prompt_builder.py)
Đầu ra  : ảnh trong outputs/generated/<condition>/ + nhật ký outputs/experiment_log.jsonl

Usage:
    python generation/run_pipeline.py --dry-run --limit 4
    python generation/run_pipeline.py --conditions M0_text_only --limit 2
    python generation/run_pipeline.py --conditions M0_text_only,M1_random,M2_top1,M3_topk
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BASE_DIR = Path(__file__).parent.parent
COMFYUI_DIR = BASE_DIR / "ComfyUI"
COMFYUI_INPUT_DIR = COMFYUI_DIR / "input"
COMFYUI_OUTPUT_DIR = COMFYUI_DIR / "output"
PROMPTS_JSON = BASE_DIR / "outputs" / "prompts.json"
EXPERIMENT_LOG = BASE_DIR / "outputs" / "experiment_log.jsonl"
TEXT_ONLY_WORKFLOW = BASE_DIR / "generation" / "workflows" / "sdxl_text_only.json"
IP_ADAPTER_WORKFLOW = BASE_DIR / "generation" / "workflows" / "sdxl_ip_adapter.json"
IP_ADAPTER_MULTI_WORKFLOW = BASE_DIR / "generation" / "workflows" / "sdxl_ip_adapter_multi.json"

# ComfyUI mô tả workflow bằng đồ thị các "node", mỗi node có 1 ID dạng chuỗi số.
# 2 dict dưới ÁNH XẠ tên dễ hiểu -> ID node trong file template, để code biết cần
# sửa node nào (vd nhét prompt vào node "positive", seed vào node "sampler"...).
TEXT_ONLY_NODES = {       # cho workflow M0 (không ảnh tham chiếu)
    "positive": "2",
    "negative": "3",
    "latent": "4",
    "sampler": "5",
    "save": "7",
}

IP_ADAPTER_NODES = {      # cho workflow M1/M2 (1 ảnh tham chiếu)
    "positive": "2",
    "negative": "3",
    "reference": "4",
    "latent": "8",
    "sampler": "9",
    "save": "11",
}

IP_ADAPTER_MULTI_NODES = {  # cho workflow M3_topk (3 ảnh -> ImageBatch -> embed average)
    "positive": "2",
    "negative": "3",
    "reference": "4",       # ảnh ref #1
    "reference2": "12",      # ảnh ref #2
    "reference3": "13",      # ảnh ref #3
    "latent": "8",
    "sampler": "9",
    "save": "11",
}


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Ghi nối thêm 1 bản ghi vào file JSONL (mỗi dòng là 1 JSON). Ghi từng dòng nên
    nếu chạy nửa chừng bị dừng vẫn giữ được nhật ký của các ảnh đã sinh xong."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:  # "a" = append (ghi thêm, không xoá cũ)
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def request_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    """Hàm gọi HTTP dùng chung tới ComfyUI; bọc lỗi mạng/HTTP thành thông báo dễ hiểu."""
    data = None
    headers = {}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {error_body}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not connect to ComfyUI at {url}: {exc.reason}") from exc

    return json.loads(body) if body else {}


def ping_comfyui(server: str) -> None:
    request_json("GET", f"{server}/system_stats", timeout=10)


def submit_prompt(server: str, workflow: dict[str, Any], client_id: str) -> str:
    """Gửi 1 workflow sang ComfyUI để xếp hàng render. Trả về prompt_id để theo dõi tiến độ."""
    response = request_json("POST", f"{server}/prompt", {"prompt": workflow, "client_id": client_id})
    if "error" in response:
        raise RuntimeError(json.dumps(response["error"], ensure_ascii=False))
    if "prompt_id" not in response:
        raise RuntimeError(f"ComfyUI did not return prompt_id: {response}")
    return response["prompt_id"]


def get_history(server: str, prompt_id: str) -> dict[str, Any]:
    return request_json("GET", f"{server}/history/{prompt_id}", timeout=30)


def wait_for_history(server: str, prompt_id: str, poll_seconds: float, timeout_seconds: int) -> dict[str, Any]:
    """
    Chờ ComfyUI render xong bằng cách "hỏi thăm" (polling) liên tục.
    Render ảnh tốn nhiều giây tới vài phút, nên cứ vài giây hỏi /history 1 lần đến khi
    thấy prompt_id xuất hiện (đã xong) hoặc quá hạn (timeout) thì báo lỗi.
    """
    started = time.perf_counter()

    while True:
        history = get_history(server, prompt_id)
        if prompt_id in history:
            return history[prompt_id]  # đã render xong -> trả kết quả

        elapsed = time.perf_counter() - started
        if elapsed > timeout_seconds:  # chờ quá lâu -> dừng để khỏi treo vô hạn
            raise TimeoutError(f"Timed out waiting for prompt {prompt_id} after {timeout_seconds}s")

        time.sleep(poll_seconds)  # nghỉ vài giây rồi hỏi lại


def save_prefix_from_output_path(output_path: str) -> str:
    path = Path(output_path)
    if path.suffix:
        path = path.with_suffix("")
    return str(Path("visual_rag") / path.parent.name / path.name)


def copy_reference_to_comfy_input(reference_path: str, job: dict[str, Any], ref_index: int = 0) -> str:
    """Sao ảnh tham chiếu vào thư mục input của ComfyUI (vì ComfyUI chỉ đọc ảnh từ thư mục đó).
    ref_index >0 để đặt tên khác nhau khi 1 job có nhiều ảnh (M3 multi-reference)."""
    source = BASE_DIR / reference_path
    if not source.exists():
        raise FileNotFoundError(f"Reference image not found: {source}")

    target_dir = COMFYUI_INPUT_DIR / "visual_rag_refs" / job["condition"]
    target_dir.mkdir(parents=True, exist_ok=True)
    suffix = source.suffix.lower() or ".jpg"
    ref_tag = f"_ref{ref_index + 1}" if ref_index else ""
    target_name = f"brief_{int(job['brief_id']):03d}_seed_{job['seed_index']}{ref_tag}{suffix}"
    target = target_dir / target_name
    shutil.copy2(source, target)

    return str(target.relative_to(COMFYUI_INPUT_DIR))


def select_reference_paths(job: dict[str, Any], m3_mode: str) -> list[str]:
    """Trả về danh sách ảnh tham chiếu cần dùng cho job.
    - M1/M2: luôn 1 ảnh.
    - M3_topk: 'average' -> dùng tối đa 3 ảnh (workflow multi); 'first' -> chỉ ảnh đầu (fallback 1-ref)."""
    paths = job.get("reference_paths") or []
    if not paths:
        return []

    if job["condition"] == "M3_topk" and m3_mode == "average":
        return paths[:3]

    return paths[:1]


def patch_workflow(
    workflow_template: dict[str, Any],
    job: dict[str, Any],
    nodes: dict[str, str],
    reference_image_names: list[str] | None,
) -> dict[str, Any]:
    """
    Lấy workflow MẪU rồi "điền" tham số của job vào đúng các node (prompt, kích thước,
    seed, tên file lưu, ảnh tham chiếu). Trả về 1 workflow hoàn chỉnh để gửi đi render.
    reference_image_names: danh sách tên ảnh (1 ảnh cho M1/M2, tối đa 3 cho M3 multi).
    """
    # json -> chuỗi -> json: cách sao chép sâu (deep copy) để mỗi job có bản riêng,
    # tránh sửa nhầm lên template gốc dùng chung.
    workflow = json.loads(json.dumps(workflow_template))

    workflow[nodes["positive"]]["inputs"]["text"] = job["positive_prompt"]   # prompt tích cực
    workflow[nodes["negative"]]["inputs"]["text"] = job["negative_prompt"]   # prompt loại trừ
    workflow[nodes["latent"]]["inputs"]["width"] = int(job["width"])         # chiều rộng ảnh
    workflow[nodes["latent"]]["inputs"]["height"] = int(job["height"])       # chiều cao ảnh
    workflow[nodes["sampler"]]["inputs"]["seed"] = int(job["seed"])          # seed -> tái lập được
    workflow[nodes["save"]]["inputs"]["filename_prefix"] = save_prefix_from_output_path(job["output_path"])

    # Điền ảnh tham chiếu vào các node "reference", "reference2", "reference3" theo thứ tự.
    # M1/M2 chỉ có 1 ảnh; M3 multi có 3 ảnh -> map vào 3 node LoadImage tương ứng.
    ref_node_keys = ["reference", "reference2", "reference3"]
    for ref_name, key in zip(reference_image_names or [], ref_node_keys):
        node_id = nodes.get(key)
        if node_id is None:
            raise ValueError(f"Workflow node map thiếu '{key}' nhưng job có {len(reference_image_names)} ảnh")
        workflow[node_id]["inputs"]["image"] = ref_name

    return workflow


def generated_images_from_history(history_item: dict[str, Any], save_node_id: str) -> list[Path]:
    outputs = history_item.get("outputs", {})
    save_output = outputs.get(save_node_id, {})
    images = save_output.get("images", [])
    paths = []

    for image in images:
        filename = image["filename"]
        subfolder = image.get("subfolder") or ""
        image_type = image.get("type", "output")

        if image_type != "output":
            continue

        paths.append(COMFYUI_OUTPUT_DIR / subfolder / filename)

    return paths


def history_diagnostics(history_item: dict[str, Any]) -> str:
    status = history_item.get("status", {})
    messages = history_item.get("messages", [])
    outputs = history_item.get("outputs", {})

    details = {
        "status": status,
        "output_node_ids": list(outputs.keys()),
        "messages": messages[-5:] if isinstance(messages, list) else messages,
    }
    return json.dumps(details, ensure_ascii=False, indent=2)


def latest_image_for_prefix(filename_prefix: str) -> Path | None:
    prefix_path = Path(filename_prefix)
    search_dir = COMFYUI_OUTPUT_DIR / prefix_path.parent
    stem = prefix_path.name

    if not search_dir.exists():
        return None

    candidates = [
        path
        for path in search_dir.glob(f"{stem}*.png")
        if path.is_file()
    ]
    if not candidates:
        return None

    return max(candidates, key=lambda path: path.stat().st_mtime)


def copy_generated_image(
    history_item: dict[str, Any],
    save_node_id: str,
    output_path: str,
    filename_prefix: str,
) -> Path:
    """Lấy ảnh ComfyUI vừa render (từ thư mục output của nó) chép sang đúng vị trí outputs/ của dự án."""
    generated = generated_images_from_history(history_item, save_node_id)
    if not generated:
        # Dự phòng: nếu lịch sử không khai báo ảnh, tự dò file mới nhất khớp tiền tố tên.
        fallback = latest_image_for_prefix(filename_prefix)
        if fallback is None:
            raise RuntimeError(
                f"No generated images found in ComfyUI history for save node {save_node_id}.\n"
                f"History diagnostics:\n{history_diagnostics(history_item)}"
            )
        generated = [fallback]

    source = generated[0]
    if not source.exists():
        raise FileNotFoundError(f"Generated image reported by ComfyUI does not exist: {source}")

    target = BASE_DIR / output_path
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def filter_jobs(
    jobs: list[dict[str, Any]],
    conditions: set[str] | None,
    start: int,
    limit: int | None,
    skip_existing: bool,
) -> list[dict[str, Any]]:
    """Lọc danh sách job theo tham số dòng lệnh: chọn điều kiện, bỏ ảnh đã có, cắt đoạn (start/limit)."""
    filtered = []

    for job in jobs:
        if conditions and job["condition"] not in conditions:
            continue  # bỏ job không thuộc các điều kiện người dùng yêu cầu
        if skip_existing and (BASE_DIR / job["output_path"]).exists():
            continue  # --skip-existing: ảnh đã sinh rồi thì khỏi sinh lại (chạy tiếp khi bị gián đoạn)
        filtered.append(job)

    if start:
        filtered = filtered[start:]
    if limit is not None:
        filtered = filtered[:limit]

    return filtered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    parser.add_argument("--prompts", type=Path, default=PROMPTS_JSON)
    parser.add_argument("--text-workflow", type=Path, default=TEXT_ONLY_WORKFLOW)
    parser.add_argument("--ip-workflow", type=Path, default=IP_ADAPTER_WORKFLOW)
    parser.add_argument("--ip-multi-workflow", type=Path, default=IP_ADAPTER_MULTI_WORKFLOW)
    parser.add_argument("--conditions", default=None, help="Comma-separated conditions, e.g. M0_text_only,M2_top1")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--timeout-seconds", type=int, default=900)
    parser.add_argument(
        "--m3-mode",
        choices=["average", "first"],
        default="average",
        help="average: 3 ảnh top-k -> embed average (workflow multi). first: chỉ ảnh đầu (fallback 1-ref).",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    conditions = set(args.conditions.split(",")) if args.conditions else None
    jobs = load_json(args.prompts)
    text_workflow = load_json(args.text_workflow)
    ip_workflow = load_json(args.ip_workflow)
    ip_multi_workflow = load_json(args.ip_multi_workflow)
    selected_jobs = filter_jobs(jobs, conditions, args.start, args.limit, args.skip_existing)

    print(f"Jobs selected: {len(selected_jobs)}")
    if args.dry_run:
        for job in selected_jobs[:10]:
            print(
                f"DRY RUN {job['condition']} brief={job['brief_id']:03d} "
                f"seed={job['seed']} refs={len(job.get('reference_paths') or [])}"
            )
        if len(selected_jobs) > 10:
            print(f"... {len(selected_jobs) - 10} more jobs")
        return

    ping_comfyui(args.server)            # kiểm tra ComfyUI có đang chạy không trước khi bắt đầu
    client_id = str(uuid.uuid4())        # mã client ngẫu nhiên để ComfyUI phân biệt phiên gọi

    # Vòng lặp chính: lần lượt sinh từng ảnh.
    for index, job in enumerate(selected_jobs, start=1):
        started = time.perf_counter()    # bấm giờ để đo thời gian sinh mỗi ảnh
        condition = job["condition"]
        print(f"[{index}/{len(selected_jobs)}] {condition} brief #{int(job['brief_id']):03d} seed {job['seed']}")

        # Chọn workflow theo điều kiện:
        #   M0            -> text-only (không ảnh tham chiếu)
        #   M1/M2         -> IP-Adapter 1 ảnh
        #   M3 (average)  -> IP-Adapter multi 3 ảnh; M3 (first) -> như M1/M2 (1 ảnh, fallback)
        if condition == "M0_text_only":
            workflow = patch_workflow(text_workflow, job, TEXT_ONLY_NODES, reference_image_names=None)
            save_node_id = TEXT_ONLY_NODES["save"]
            copied_references: list[str] | None = None
        else:
            reference_paths = select_reference_paths(job, args.m3_mode)
            if not reference_paths:
                raise ValueError(f"{condition} job has no reference image paths")
            # Chép từng ảnh tham chiếu vào input của ComfyUI (tên khác nhau nếu nhiều ảnh).
            copied_references = [
                copy_reference_to_comfy_input(path, job, ref_index=i)
                for i, path in enumerate(reference_paths)
            ]
            if len(copied_references) > 1:
                workflow = patch_workflow(ip_multi_workflow, job, IP_ADAPTER_MULTI_NODES, copied_references)
                save_node_id = IP_ADAPTER_MULTI_NODES["save"]
            else:
                workflow = patch_workflow(ip_workflow, job, IP_ADAPTER_NODES, copied_references)
                save_node_id = IP_ADAPTER_NODES["save"]

        # Tên workflow đã dùng (để ghi nhật ký tái lập).
        if condition == "M0_text_only":
            workflow_name = args.text_workflow.name
        elif copied_references and len(copied_references) > 1:
            workflow_name = args.ip_multi_workflow.name
        else:
            workflow_name = args.ip_workflow.name

        # Gửi -> chờ xong -> lấy ảnh về đúng thư mục kết quả.
        prompt_id = submit_prompt(args.server, workflow, client_id)
        history_item = wait_for_history(args.server, prompt_id, args.poll_seconds, args.timeout_seconds)
        filename_prefix = workflow[save_node_id]["inputs"]["filename_prefix"]
        output_file = copy_generated_image(history_item, save_node_id, job["output_path"], filename_prefix)
        elapsed = time.perf_counter() - started  # thời gian sinh ảnh này (giây)

        record = {
            "prompt_id": prompt_id,
            "brief_id": job["brief_id"],
            "brief_title": job["brief_title"],
            "condition": condition,
            "seed": job["seed"],
            "seed_index": job["seed_index"],
            "reference_paths": job.get("reference_paths") or [],
            "comfyui_references": copied_references,
            "output_path": str(output_file.relative_to(BASE_DIR)),
            "generation_time_seconds": elapsed,
            "workflow": workflow_name,
        }
        # Ghi 1 dòng nhật ký cho ảnh vừa sinh -> phục vụ phân tích/đối chiếu khi đánh giá kết quả.
        write_jsonl(EXPERIMENT_LOG, record)
        print(f"  saved: {record['output_path']} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
