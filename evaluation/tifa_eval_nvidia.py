#!/usr/bin/env python3
"""
TIFA qua NVIDIA NIM (build.nvidia.com) — model mặc định meta/llama-3.2-90b-vision-instruct.

Theo Hu et al. (2023): với mỗi brief sinh bộ câu hỏi yes/no về chi tiết bắt buộc
(sản phẩm, màu, bối cảnh, số lượng, quan hệ không gian); VLM trả lời từng câu trên ảnh;
TIFA = tỉ lệ "yes". Câu hỏi sinh 1 lần/brief rồi cache → M0–M3 dùng chung (so sánh công bằng).

Gọi endpoint OpenAI-compatible của NVIDIA bằng `requests` (không cần cài openai).
Ảnh được thu nhỏ về <=512px, nén JPEG, nhúng base64 (tránh giới hạn ~180KB inline của NIM).

Key:   export NVIDIA_API_KEY="nvapi-..."   (hoặc --api-key)
Usage: evaluation/eval_env/bin/python evaluation/tifa_eval_nvidia.py --seed-index 1
       ... --limit 3            # chạy thử
       ... --questions-only     # chỉ sinh & cache câu hỏi

Reads:  briefs.json, outputs/prompts.json (nếu có), outputs/generated/<cond>/brief_XXX_seed_N.png
Writes: tifa_questions.json, tifa_scores.json, tifa_by_method.json,
        tifa_by_industry.json, tifa_analysis.md  (trong evaluation/)
"""
from __future__ import annotations
import argparse, base64, io, json, os, re, sys, time
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "evaluation"
GEN = ROOT / "outputs" / "generated"
API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
CONDITIONS_DEFAULT = ["M0_text_only", "M1_random", "M2_top1", "M3_topk"]
COND_TO_METHOD = {"M0_text_only": "M0", "M1_random": "M1", "M2_top1": "M2", "M3_topk": "M3"}


def _industry_map():
    m = {}
    def s(a, b, name):
        for i in range(a, b + 1):
            m[i] = name
    s(1, 8, "Thực phẩm"); s(9, 15, "Đồ uống"); s(16, 22, "Mỹ phẩm")
    s(23, 28, "Thời trang"); s(29, 34, "Du lịch"); s(35, 41, "Giáo dục")
    s(42, 50, "Điện tử & phụ kiện công nghệ")
    m[45] = "Đồ uống"
    return m

INDUSTRY = _industry_map()


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def _extract_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start = text.find("[")
    if start == -1:
        start = text.find("{")
    end = max(text.rfind("]"), text.rfind("}"))
    if start != -1 and end != -1:
        text = text[start:end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Truncated array fallback: extract yes/no tokens from partial response
        if start != -1 and text[start:start + 1] == "[":
            tokens = re.findall(r'"?(yes|no)"?', text[start:], re.IGNORECASE)
            if tokens:
                return tokens
        raise


def chat(api_key, model, content, max_tokens=512, retries=4):
    """Một lượt chat. content = str hoặc list (text + image_url)."""
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    payload = {"model": model,
               "messages": [{"role": "user", "content": content}],
               "temperature": 0.2, "top_p": 0.7, "max_tokens": max_tokens, "stream": False}
    for attempt in range(retries):
        try:
            r = requests.post(API_URL, headers=headers, json=payload, timeout=240)
            if r.status_code == 429 or r.status_code >= 500:
                wait = 2 ** attempt
                log(f"  HTTP {r.status_code}, nghỉ {wait}s rồi thử lại"); time.sleep(wait); continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except requests.RequestException as e:
            wait = 2 ** attempt
            log(f"  lỗi mạng ({e}), nghỉ {wait}s"); time.sleep(wait)
    raise RuntimeError("Hết số lần thử lại")


def img_data_url(img_path, max_side=512, quality=80):
    """Thu nhỏ + nén JPEG + base64 (giữ <180KB để gửi inline cho NIM)."""
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        im = im.resize((int(w * s), int(h * s)), Image.LANCZOS)
    b = b""
    for q in (quality, 65, 50, 40):
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=q)
        b = buf.getvalue()
        if len(b) <= 180_000:
            break
    return "data:image/jpeg;base64," + base64.b64encode(b).decode()


def gen_questions(api_key, model, brief, prompt_text):
    sys_prompt = (
        "You create faithfulness-check questions for advertising images (TIFA method). "
        "Given a product brief, list 5-6 yes/no questions checking MANDATORY details that must "
        "appear in the image: correct product, correct main colors, correct context/scene, "
        "count and spatial relations if any. Each question must be answerable by looking at the "
        "image alone, phrased so a CORRECT image answers 'yes'. "
        "Return ONLY a JSON array of question strings, no explanation."
    )
    user = (
        f"Product: {brief.get('product','')}\n"
        f"Title: {brief.get('title','')}\n"
        f"Context: {brief.get('context','')}\n"
        f"Colors: {brief.get('colors','')}\n"
        f"Message: {brief.get('message','')}\n"
        + (f"Image prompt: {prompt_text}\n" if prompt_text else "")
    )
    txt = chat(api_key, model, sys_prompt + "\n\n" + user, max_tokens=512)
    qs = _extract_json(txt)
    return [q for q in qs if isinstance(q, str) and q.strip()][:6]


def score_image(api_key, model, img_path, questions):
    q_block = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions))
    instr = ("Look at the image and answer each yes/no question below. "
             "Return ONLY a JSON array of 'yes' or 'no' values in the same order as the questions.\n\n" + q_block)
    content = [{"type": "text", "text": instr},
               {"type": "image_url", "image_url": {"url": img_data_url(img_path)}}]
    for attempt in range(2):
        try:
            txt = chat(api_key, model, content, max_tokens=512)
            ans = _extract_json(txt)
            bits = [1 if str(a).strip().lower().startswith("y") else 0 for a in ans][: len(questions)]
            if not bits:
                return None, []
            return sum(bits) / len(bits), bits
        except (json.JSONDecodeError, ValueError) as e:
            if attempt == 0:
                # Retry with an even stricter prompt that forces compact output
                strict = (f"Answer ONLY with a JSON array of exactly {len(questions)} values, "
                          f"each either \"yes\" or \"no\". No other text. "
                          f"Example for 3 questions: [\"yes\",\"no\",\"yes\"]\n\n" + q_block)
                content = [{"type": "text", "text": strict},
                           {"type": "image_url", "image_url": {"url": img_data_url(img_path)}}]
                log(f"  parse failed ({e}), retrying with stricter prompt")
                time.sleep(1)
            else:
                raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key")
    ap.add_argument("--model", default="meta/llama-3.2-90b-vision-instruct")
    ap.add_argument("--conditions", default=",".join(CONDITIONS_DEFAULT))
    ap.add_argument("--seed-index", type=int, default=None)
    ap.add_argument("--n-briefs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--questions-only", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--fill-missing", action="store_true",
                    help="Load existing tifa_scores.json and only evaluate missing entries")
    ap.add_argument("--gen-dir", default=str(GEN),
                    help="Image root dir (default outputs/generated = V1). Use outputs/generated_v2 for V2.")
    ap.add_argument("--out-suffix", default="",
                    help="Suffix for output files, e.g. '_v2' → tifa_v2_scores.json (default '' = V1).")
    args = ap.parse_args()

    gen_root = Path(args.gen_dir)
    sfx = args.out_suffix

    api_key = args.api_key or os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        log("Chưa có NVIDIA_API_KEY. export NVIDIA_API_KEY=nvapi-... hoặc --api-key"); sys.exit(1)

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    briefs = {b["id"]: b for b in json.loads((ROOT / "briefs.json").read_text())}

    prompts = {}
    pj = ROOT / "outputs" / f"prompts{sfx}.json"
    if not pj.exists():
        pj = ROOT / "outputs" / "prompts.json"
    if pj.exists():
        try:
            pdata = json.loads(pj.read_text())
            if isinstance(pdata, list):
                for p in pdata:
                    prompts.setdefault(p.get("brief_id"), p.get("positive_prompt", p.get("prompt", "")))
        except Exception:
            pass

    # 1) Câu hỏi: cache theo brief
    qcache_path = EVAL / "tifa_questions.json"
    qcache = json.loads(qcache_path.read_text()) if qcache_path.exists() else {}
    ids = sorted(briefs)
    if args.n_briefs:
        ids = ids[: args.n_briefs]
    for bid in ids:
        if str(bid) in qcache:
            continue
        try:
            qs = gen_questions(api_key, args.model, briefs[bid], prompts.get(bid, ""))
            qcache[str(bid)] = qs
            log(f"[Q] brief {bid}: {len(qs)} câu")
            qcache_path.write_text(json.dumps(qcache, ensure_ascii=False, indent=2))
            time.sleep(args.sleep)
        except Exception as e:
            log(f"[Q] brief {bid} lỗi: {e}")
    if args.questions_only:
        log("Đã sinh xong câu hỏi (questions-only)."); return

    # 2) Chấm ảnh
    scores_path = EVAL / f"tifa{sfx}_scores.json"

    # --fill-missing: load existing scores and build skip set so we only eval missing entries
    if args.fill_missing and scores_path.exists():
        existing = json.loads(scores_path.read_text())
        backup = EVAL / f"tifa{sfx}_scores_before_fill.json"
        backup.write_text(json.dumps(existing, ensure_ascii=False, indent=2))
        log(f"Backed up {len(existing)} existing scores → {backup.name}")
        scored_set = {(e["method"], e["brief_id"], e["seed_index"]) for e in existing}
        scores = list(existing)
    else:
        scored_set = set()
        scores = []

    for cond in conditions:
        method = COND_TO_METHOD.get(cond, cond)
        cdir = gen_root / cond
        if not cdir.exists():
            log(f"Bỏ qua {cond}: không có thư mục ảnh"); continue
        count = 0
        skipped = 0
        for f in sorted(cdir.glob("brief_*_seed_*.png")):
            mobj = re.match(r"brief_(\d+)_seed_(\d+)\.png", f.name)
            if not mobj:
                continue
            bid = int(mobj.group(1)); seed = int(mobj.group(2))
            if args.seed_index is not None and seed != args.seed_index:
                continue
            if args.n_briefs and bid not in ids:
                continue
            # Skip already-scored entries
            if (method, bid, seed) in scored_set:
                skipped += 1
                continue
            qs = qcache.get(str(bid))
            if not qs:
                continue
            if args.limit and count >= args.limit:
                break
            try:
                tifa, bits = score_image(api_key, args.model, f, qs)
                if tifa is None:
                    continue
                entry = {"brief_id": bid, "method": method, "seed_index": seed,
                         "tifa": round(tifa, 4), "n_q": len(qs), "answers": bits,
                         "industry": INDUSTRY.get(bid)}
                scores.append(entry)
                scored_set.add((method, bid, seed))
                count += 1
                log(f"[{method}] brief {bid} seed {seed}: TIFA={tifa:.2f}")
                time.sleep(args.sleep)
            except Exception as e:
                log(f"[{method}] {f.name} lỗi: {e}")
        log(f"{cond}: chấm {count} ảnh mới (bỏ qua {skipped} đã có)")

    scores_path.write_text(json.dumps(scores, ensure_ascii=False, indent=2))

    # 3) Tổng hợp theo phương án
    by_m = defaultdict(list)
    for s in scores:
        by_m[s["method"]].append(s["tifa"])
    summary = {m: {"n": len(v), "mean": round(mean(v), 4), "std": round(pstdev(v), 4) if len(v) > 1 else 0.0}
               for m, v in sorted(by_m.items())}
    (EVAL / f"tifa{sfx}_by_method.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    # 4) Theo ngành × phương án
    by_im = defaultdict(list)
    for s in scores:
        by_im[(s["industry"], s["method"])].append(s["tifa"])
    INDS = ["Thực phẩm", "Đồ uống", "Mỹ phẩm", "Thời trang", "Du lịch", "Giáo dục", "Điện tử & phụ kiện công nghệ"]
    METHODS = ["M0", "M1", "M2", "M3"]
    by_ind = {}
    for ind in INDS:
        by_ind[ind] = {m: ({"n": len(by_im[(ind, m)]), "mean": round(mean(by_im[(ind, m)]), 4)}
                           if by_im[(ind, m)] else {"n": 0, "mean": None}) for m in METHODS}
    (EVAL / f"tifa{sfx}_by_industry.json").write_text(json.dumps(by_ind, ensure_ascii=False, indent=2))

    # 5) Báo cáo markdown
    lines = ["# TIFA — Độ trung thành chi tiết (VQA, NVIDIA llama-3.2-90b-vision)", "",
             "## Trung bình theo phương án", "| Phương án | n ảnh | TIFA (mean) | std |", "|---|---|---|---|"]
    for m in METHODS:
        if m in summary:
            s = summary[m]; lines.append(f"| {m} | {s['n']} | {s['mean']:.3f} | {s['std']:.3f} |")
    lines += ["", "## TIFA theo nhóm ngành × phương án", "",
              "| Nhóm ngành | M0 | M1 | M2 | M3 |", "|---|---|---|---|---|"]
    for ind in INDS:
        row = f"| {ind} |"
        for m in METHODS:
            c = by_ind[ind][m]
            row += (f" {c['mean']:.3f} |" if c["mean"] is not None else " - |")
        lines.append(row)
    lines += ["", "*TIFA = tỉ lệ câu hỏi chi tiết được trả lời đúng (yes). Giám khảo: NVIDIA NIM "
              "meta/llama-3.2-90b-vision-instruct. Đặt cạnh CLIPScore và ImageReward (mục 5.3.3).*"]
    (EVAL / f"tifa{sfx}_analysis.md").write_text("\n".join(lines))

    log(f"\nXong. {len(scores)} ảnh. Mean: " +
        ", ".join(f"{m}={summary[m]['mean']:.3f}" for m in METHODS if m in summary))


if __name__ == "__main__":
    main()
