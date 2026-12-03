#!/usr/bin/env bash
# Chấm lại TIFA toàn bộ M0–M3 × V1–V3 trong MỘT phiên, khử trôi giữa các phiên chấm.
#
# Vì sao cần: baseline TIFA CFG 6,5 hiện được chấm 23–24/08 còn M1–M3 chấm 21/06 / 09/07 / 10/08.
# Bộ chấm trôi điểm xuống giữa các phiên (tới −0,139 ở V2), lớn ngang hiệu ứng cần đo.
#
# Kết quả ghi ra file MỚI (tifa_rs{1,2,3}_scores.json) — KHÔNG đụng dữ liệu cũ.
#
# Chạy:  bash evaluation/rescore_tifa_all.sh
# Chạy lại sau khi lỗi: chạy đúng lệnh trên, script tự bỏ qua ảnh đã chấm.

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

PY="${PYTHON:-python}"   # đặt PYTHON=... nếu không dùng python của môi trường hiện tại
SCRIPT=evaluation/tifa_eval_nvidia.py
Q=evaluation/tifa_questions.json
Q_V3=evaluation/tifa_questions.v3.json          # bản hiện tại (brief 42–50 = điện tử)
Q_V12=evaluation/tifa_questions.v12.json        # bản cũ (brief 42–50 = sản phẩm địa phương)

# ── Khoá API ──────────────────────────────────────────────────────────────────
if [ -z "${NVIDIA_API_KEY:-}" ]; then
  if [ -f evaluation/nvidia_key.txt ]; then
    NVIDIA_API_KEY="$(tr -d '[:space:]' < evaluation/nvidia_key.txt)"
    export NVIDIA_API_KEY
  else
    echo "!! Chưa có NVIDIA_API_KEY. Chạy: export NVIDIA_API_KEY=nvapi-..."; exit 1
  fi
fi

# ── Chuẩn bị hai bộ câu hỏi ───────────────────────────────────────────────────
# Brief 42–50 đã bị viết lại giữa V2 và V3 (sản phẩm địa phương → điện tử).
# Ảnh V1/V2 sinh từ brief CŨ nên phải chấm bằng bộ câu hỏi CŨ, nếu không 8 brief
# đó bị hỏi sai đề (hỏi "có smartphone không?" về ảnh khăn lụa) → toàn "no".

restore_v3() { cp "$Q_V3" "$Q"; }
trap restore_v3 EXIT INT TERM     # luôn trả cache về bản V3 khi thoát

run() {   # run <suffix> <gen-dir> <conditions> [cờ thêm]
  local sfx="$1" dir="$2" conds="$3"; shift 3
  echo
  echo "──────────────────────────────────────────────────────────────"
  echo "  tifa${sfx}_scores.json  ←  $dir  [$conds]"
  echo "──────────────────────────────────────────────────────────────"
  $PY "$SCRIPT" --gen-dir "$dir" --conditions "$conds" --out-suffix "$sfx" --sleep 0.5 "$@"
}

echo "=== Bắt đầu $(date '+%H:%M:%S') — dự kiến 2–3 giờ, ~1.200 lượt gọi API ==="

# ── V1 và V2: dùng bộ câu hỏi CŨ ──────────────────────────────────────────────
cp "$Q_V12" "$Q"
run _rs1 outputs/generated_cfg65    M0_text_only               --fill-missing
run _rs1 outputs/generated          M1_random,M2_top1,M3_topk  --fill-missing
run _rs2 outputs/generated_v2_cfg65 M0_text_only               --fill-missing
run _rs2 outputs/generated_v2       M1_random,M2_top1,M3_topk  --fill-missing

# ── V3: dùng bộ câu hỏi HIỆN TẠI ──────────────────────────────────────────────
cp "$Q_V3" "$Q"
run _rs3 outputs/generated_v3_cfg65 M0_text_only               --fill-missing
run _rs3 outputs/generated_v3       M1_random,M2_top1,M3_topk  --fill-missing

echo
echo "=== Xong $(date '+%H:%M:%S') ==="
for s in _rs1 _rs2 _rs3; do
  f="evaluation/tifa${s}_scores.json"
  [ -f "$f" ] && $PY - "$f" <<'PYEOF'
import json,sys,collections
from statistics import mean
d=json.load(open(sys.argv[1],encoding='utf-8'))
g=collections.defaultdict(list)
for r in d: g[r['method']].append(r['tifa'])
name=sys.argv[1].split('/')[-1]
print(f"{name:26} " + "  ".join(f"{m} {mean(v):.3f} (n={len(v)})" for m,v in sorted(g.items())))
PYEOF
done
echo
echo "Baseline M0 trong mỗi file là bản CFG 6,5 — cùng phiên chấm với M1–M3, dùng so trực tiếp."
