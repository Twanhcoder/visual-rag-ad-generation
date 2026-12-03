# Prompt V2 — Format prompt tạo ảnh theo Gemini (viết tay, không API)

> **Version:** 2.0.0 — 2026-07-04 (thay bản 1.x dùng meta-prompt gọi Gemini API;
> chốt 04/07: KHÔNG gọi API, chỉ mượn FORMAT prompt tạo ảnh của Gemini để viết tay)
> **Vai trò:** Tài liệu mô tả phương pháp soạn prompt V2, để giải thích trong luận
> văn và tái lập. Prompt thật nằm trong `generation/prompt_builder_v2.py`
> (`POSITIVE_PROMPTS_V2`). **V1 (`prompt_builder.py`) giữ nguyên tuyệt đối.**

## 1. V2 khác V1 ở đâu

| | V1 | V2 |
|---|---|---|
| Cách viết prompt | Ghép "lớp" có nhãn: `Main subject: … Composition: … Material: …` | MỘT câu văn xuôi theo format ảnh Gemini |
| Ngôn ngữ prompt | Tiếng Anh (đã sẵn) | Tiếng Anh |
| Độ dài | ~140 token CLIP → **bị cắt ~½ đuôi** | ~69 token TB (46/50 ≤ 77) → **không bị cắt** |
| Nguồn | Từ điển thủ công 6 lớp | Viết tay theo brief, format Gemini |
| Seed / negative / ảnh tham chiếu / M0–M3 | | **Giữ nguyên như V1** |
| Ảnh ra | `outputs/generated/` | `outputs/generated_v2/` |

Mục tiêu: ảnh V1 lệch brief; prompt ngắn-gọn-đúng-format kỳ vọng bám brief tốt hơn.

## 2. Format prompt tạo ảnh của Gemini (nguồn: image-generation prompt guide)

**Ảnh sản phẩm (product photography):**
> "A high-resolution, [ánh sáng] product photograph of [sản phẩm], [bối cảnh]. [Chi tiết ánh sáng]. [Góc máy + ống kính]. [Bảng màu]. [Tông/tâm trạng]. Square 1:1."

**Ảnh cảnh (dịch vụ/du lịch — photorealistic scene):**
> "A photorealistic [loại shot] of [chủ thể], [bối cảnh]. [Ánh sáng]. Shot from [góc] with [ống kính]. [Bảng màu]. [Tâm trạng]. Square 1:1."

**Trật tự thành phần:** subject → setting → lighting → camera angle + lens → color palette → mood → aspect ratio. Nguyên tắc Gemini: *"The more specific you are, the more control you have."*

## 3. Nguyên tắc prompt của Gemini đã áp dụng (Prompt design strategies)

| Nguyên tắc | Cách áp dụng |
|---|---|
| Clear & specific (rõ ràng, cụ thể) | Nêu rõ chủ thể, ống kính (24/35/50/85mm), kiểu ánh sáng, tông màu |
| Consistent structure (cấu trúc nhất quán) | Cả 50 prompt cùng một trật tự thành phần |
| Grounding (bám dữ liệu) | Mọi chi tiết lấy từ brief: `product`, `context`, `colors` (dịch EN), `style` |
| Đưa thông tin quan trọng lên đầu | Chủ thể (product) đứng đầu câu, không bị cắt |
| Ngắn gọn dưới giới hạn | Giữ ~55–75 token để lọt cửa sổ CLIP 77 của SDXL |

## 4. Ánh xạ brief → prompt

- **Chủ thể**: từ `product` (dịch EN, giữ tên riêng: ST25, Phu Quoc, Hoi An…).
- **Bối cảnh**: từ `context` + `search_query`.
- **Bảng màu**: từ `colors` (bỏ mã hex, dịch tên màu VI→EN như V1: "Vàng rơm"→"straw yellow").
- **Tông/style/ống kính**: từ `style` (product → 50/85mm cận cảnh; scene dịch vụ → 24/35mm wide).
- **product vs scene**: brief dịch vụ (id 29–37, 39–41) dùng mẫu "photorealistic scene";
  còn lại (gồm id 38 = sách) dùng mẫu "product photograph".

## 5. Quy trình chạy (không cần API/key)

```bash
python generation/prompt_builder_v2.py            # -> outputs/prompts_v2.json (400 job)
# sinh ảnh V2 bằng ComfyUI như V1, đọc prompts_v2.json -> outputs/generated_v2/
# đánh giá CLIPScore/ImageReward/TIFA trên generated_v2 rồi so với V1
```

Muốn chỉnh prompt brief nào → sửa trực tiếp `POSITIVE_PROMPTS_V2[id]` trong
`prompt_builder_v2.py` rồi chạy lại (deterministic, tái lập y hệt).
