# Visual RAG for Advertising Image Synthesis

Code, prompts and per-image scores for the paper *Visual Retrieval-Augmented Generation for Advertising Image Synthesis: A Training-Free Empirical Study with SDXL and IP-Adapter*.

The study retrieves reference images with CLIP and injects them into an unmodified SDXL through IP-Adapter, with no component fine-tuned. Each of 50 advertising briefs is generated under four conditions with two seeds, across three pipeline configurations.

| Condition | Reference strategy |
|---|---|
| M0 | Text only (baseline) |
| M1 | One random image from the bank |
| M2 | Top-1 retrieved image |
| M3 | Top-3 retrieved images, MMR-filtered, embeddings averaged |

| Configuration | Prompt | Reference bank | Seeds |
|---|---|---|---|
| V1 | Vietnamese content in an English frame | Unsplash Lite | Differ per condition |
| V2 | Rewritten English prose | Unsplash Lite | Differ per condition |
| V3 | V2 prompts, 8 briefs replaced | Pitt Ads (28,559 images) | Shared across conditions |

All conditions use SDXL Base 1.0 at 1024×1024, 30 DPM++ 2M steps and CFG 6.5. IP-Adapter uses weight 0.3 and `end_at` 0.8, except in the ablations: `end_at` 0.4 and 0.6 (Table 3) and weights 0.25, 0.20 and 0.10 (weight sweep, V3 M3). A further V2 run regenerates M1–M3 with the seed of M0 on the 42 common briefs (Sec. 2.5).

## Quick check: reproduce the paper's tables

This needs no GPU, model, image or API key, and takes a few seconds.

```bash
git clone https://github.com/Twanhcoder/visual-rag-ad-generation.git
cd visual-rag-ad-generation
python3 -m venv .venv && source .venv/bin/activate
pip install scipy
python evaluation/reproduce_paper_tables.py
```

The script recomputes Tables 2 and 3 from the per-image scores in `evaluation/scores/`, then the brief-level tests with Holm correction for `end_at`, the IP-Adapter weight sweep and the shared-seed V2 run.

## Data in this repository

| Path | Content |
|---|---|
| `briefs/` | The 50 advertising briefs: `briefs_V1_V2.json` (V1, V2) and `briefs_V3.json` (V3; briefs 42–44 and 46–50 replaced by consumer-electronics products). See `briefs/README.md` |
| `data/seeds_v1_v2_v3.csv` | Seed of every generated image used in the paper |
| `data/reference_images_used.csv` | Reference images injected through IP-Adapter, as Unsplash image identifiers and Pitt Ads file names only |
| `evaluation/scores/` | Per-image CLIPScore, ImageReward, TIFA, VQAScore (`clip-flant5-xl`) and HPSv2.1 scores |
| `evaluation/brief_industry_map_v1v2_v3.json` | Sector label of each brief in V1/V2 and in V3 |
| `outputs/prompts*.json`, `outputs/retrieval*/` | Generation jobs and retrieval results; reference records keep only identifiers and retrieval scores |

Reference images and their dataset metadata (captions, tags, colours, EXIF, URLs) are **not** redistributed. The Unsplash Lite Dataset 1.4.0 is used under the Unsplash Dataset Terms, which prohibit redistribution; the Pitt Ads image dataset (Hussain et al., CVPR 2017) is provided by its authors for research purposes without a stated licence. Generated images (about 2.1 GB) are available from the authors on request.

## Requirements for the full pipeline

| | |
|---|---|
| Tested on | macOS on Apple Silicon (MPS), Python 3.11 |
| Other platforms | Not tested. The retrieval and scoring scripts select MPS or CPU only, so they run on CPU elsewhere. ComfyUI picks its own device |
| Disk | About 10 GB for models, 15 GB for the Pitt Ads bank, 2 GB for the generated images |
| TIFA only | An [NVIDIA NIM](https://build.nvidia.com) API key |

## Installation

Two environments are needed because ImageReward requires an older `transformers` than the retrieval stack.

**1. Retrieval and generation**

```bash
conda create -n visual-rag python=3.11 -y
conda activate visual-rag
pip install -r requirements.txt
```

**2. Evaluation**

```bash
conda create -n visual-rag-eval python=3.11 -y
conda activate visual-rag-eval
pip install --no-deps -r requirements-eval.txt
```

**3. ComfyUI and IP-Adapter**, inside the repository root and at the commits used in the study:

```bash
git clone https://github.com/comfyanonymous/ComfyUI.git
git -C ComfyUI checkout ef6722f6
git clone https://github.com/cubiq/ComfyUI_IPAdapter_plus.git ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus
git -C ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus checkout a0f451a
conda activate visual-rag
pip install -r ComfyUI/requirements.txt
```

**4. Model weights**

```bash
curl -L -o ComfyUI/models/checkpoints/sd_xl_base_1.0.safetensors https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors
```

```bash
mkdir -p ComfyUI/models/ipadapter
curl -L -o ComfyUI/models/ipadapter/ip-adapter_sdxl_vit-h.safetensors https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter_sdxl_vit-h.safetensors
```

```bash
curl -L -o ComfyUI/models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors
```

CLIP ViT-B/32 and ImageReward-v1.0 download automatically on first use.

## Data

The heavy data is not stored in Git.

| Data | Size | Where to get it |
|---|---|---|
| Briefs, prompts, retrieval results, per-image scores | 10 MB | Included in this repository |
| Generated images used in the paper | About 2 GB | [Release `data-v1`](https://github.com/Twanhcoder/visual-rag-ad-generation/releases/tag/data-v1) |
| Pitt Ads reference bank | About 15 GB | Built from the source with `prepare_pitt_ads.py` (step 1 below) |
| Unsplash Lite (V1 and V2 bank) | | [Unsplash Dataset](https://unsplash.com/data) |

To use the generated images, download the archives from the release and unzip them at the repository root. Their paths match the `output_path` fields in the prompt files.

```bash
unzip generated_v1.zip && unzip generated_v2.zip && unzip generated_v3.zip
```

The Pitt Ads images are not redistributed here because the licence of the mirror is listed as unknown and the advertisements may belong to third parties. The script downloads them from the [Hugging Face mirror](https://huggingface.co/datasets/creative-graphic-design/PittImageVideoAdsDataset), pinned to revision `6c9f2b5f1d5ddb362b27159539553d5a8f4cec7c`. The original dataset is described in Hussain et al., CVPR 2017.

## Running the pipeline (V3)

**1. Build the Pitt Ads bank and the vector index**

```bash
conda activate visual-rag
python ingestion/prepare_pitt_ads.py --metadata-only --source-mode parquet --target-count 0
python ingestion/prepare_pitt_ads.py --source-mode parquet --target-count 0
python ingestion/ingest.py --data datasets/pitt_ads_hf/pitt_ads_data.json
```

**2. Retrieve the reference images**

```bash
python generation/batch_retrieve.py --output-dir outputs/retrieval_v3
```

With the same index, this selects the same 250 references as the committed `outputs/retrieval_v3/retrieval_results.json`.

**3. Generate images.** Start ComfyUI in a separate terminal, then submit the jobs. M0 has its own prompt file and workflow because it was regenerated at CFG 6.5.

```bash
python ComfyUI/main.py --listen 127.0.0.1 --port 8188
```

```bash
python generation/run_pipeline.py --prompts outputs/prompts_v3_m0_cfg65.json --text-workflow generation/workflows/sdxl_text_only_cfg65.json --skip-existing
```

```bash
python generation/run_pipeline.py --prompts outputs/prompts_v3.json --conditions M1_random,M2_top1,M3_topk --skip-existing
```

Use `--limit 1` first to confirm that the setup works.

**4. Score with CLIPScore and ImageReward**

```bash
conda activate visual-rag-eval
python evaluation/evaluate.py --prompts outputs/prompts_v3_m0_cfg65.json --suffix _v3_cfg65 --conditions M0_text_only
python evaluation/evaluate.py --prompts outputs/prompts_v3.json --suffix _v3 --conditions M1_random,M2_top1,M3_topk
```

New scores are written to `evaluation/`, so the archived results in `evaluation/scores/` stay untouched.

**5. Score with TIFA**

```bash
export NVIDIA_API_KEY="nvapi-..."
bash evaluation/rescore_tifa_all.sh
```

This scores V1 to V3 in one session, about 1,200 API calls over 2 to 3 hours. V1 and V2 use `tifa_questions.v12.json`, V3 uses `tifa_questions.v3.json`, and the script needs the images of all three configurations.

## Which file produced which result

| Result | Prompts | Workflows | Scores in `evaluation/scores/` |
|---|---|---|---|
| V1, M0 | `prompts_m0_cfg65.json` | `sdxl_text_only_cfg65` | `m0_cfg65` |
| V1, M1–M3 | `prompts.json` | `sdxl_ip_adapter`, `sdxl_ip_adapter_multi` | `m1`, `m2`, `m3` |
| V2, M0 | `prompts_v2_m0_cfg65.json` | `sdxl_text_only_cfg65` | `m0_v2_cfg65` |
| V2, M1–M3 | `prompts_v2.json` | `sdxl_ip_adapter`, `sdxl_ip_adapter_multi` | `m1_v2`, `m2_v2`, `m3_v2` |
| V3, M0 | `prompts_v3_m0_cfg65.json` | `sdxl_text_only_cfg65` | `m0_v3_cfg65` |
| V3, M1–M3 | `prompts_v3.json` | `sdxl_ip_adapter`, `sdxl_ip_adapter_multi` | `m1_v3`, `m2_v3`, `m3_v3` |
| Table 3, V2, `end_at` 0.4 | `prompts_v2_early04_full.json` | `sdxl_ip_adapter_early04`, `sdxl_ip_adapter_multi_early04` | `m2_early04`, `m3_early04` |
| Table 3, V3 M3, `end_at` 0.4 / 0.6 | `prompts_v3_e04.json`, `prompts_v3_e06.json` | `sdxl_ip_adapter_multi_early04`, `sdxl_ip_adapter_multi_e06` | `m3_v3_e04`, `m3_v3_e06` |
| Weight sweep, V3 M3, 0.25 / 0.20 / 0.10 | `prompts_w025.json`, `prompts_w020.json`, `prompts_w010.json` | `sdxl_ip_adapter_multi_w025`, `_w020`, `_w010` | `m3_w025`, `m3_w020`, `m3_w010` |
| V2 M1–M3, shared seed (42 briefs) | `prompts_v2_g0_sharedseed.json` | `sdxl_ip_adapter`, `sdxl_ip_adapter_multi` | `m1_v2_g0`, `m2_v2_g0`, `m3_v2_g0` |
| VQAScore / HPSv2 | | | `vqa_hps_scores` (V1–V3), `vqa_hps_scores_g0g1` (the three rows above) |
| TIFA, V1 / V2 / V3 | | | `tifa_rs1`, `tifa_rs2`, `tifa_rs3` |

## Repository layout

```
briefs.json              50 briefs, current version (V3)
briefs_legacy_v1v2.json  Version used by V1 and V2; 8 briefs differ
ingestion/               Bank preparation, CLIP indexing, retrieval checks
generation/              Retrieval per brief, prompt builders, ComfyUI runner, workflows
outputs/                 Prompt files and retrieval results
evaluation/              Scoring scripts, TIFA questions, reproduce_paper_tables.py
evaluation/scores/       Per-image scores behind the paper's tables
```

## Reproducibility notes

- **Treat the committed prompt files as authoritative.** `prompt_builder_v3.py` and `prompt_builder.py --briefs briefs_legacy_v1v2.json` rebuild `prompts_v3.json` and `prompts.json` exactly. `prompt_builder_v2.py` no longer rebuilds `prompts_v2.json`, because the prompts of 8 briefs in that script were later replaced for V3.
- **V1 and V2 regeneration needs Unsplash images.** That bank is no longer part of the pipeline. `outputs/retrieval_results.json` and `data/reference_images_used.csv` record each reference's Unsplash image identifier, not the image or its URL; the images must be obtained from the Unsplash Lite Dataset. The V1 and V2 generated images are available in the release.
- **V2 and V3 compare on 42 briefs.** Eight briefs were rewritten between them, so direct comparisons exclude those.
- **TIFA is not deterministic.** The VQA model runs at temperature 0.2 on a hosted endpoint, so a rescoring will differ slightly. Compare conditions only within one scoring session, as the `tifa_rs*` files do. The VLM used for TIFA (Llama-3.2-90B-Vision on NVIDIA NIM) was retired by the provider in December 2026, so the `end_at` 0.6, weight-sweep and shared-seed runs report VQAScore instead of TIFA.
- **Image regeneration may not match pixel for pixel** on different hardware or library versions, even with the same seed.

## License

The code in this repository is released under the [MIT License](LICENSE). SDXL, IP-Adapter, ComfyUI, ComfyUI_IPAdapter_plus, CLIP, ImageReward and the Pitt Ads dataset are subject to their own licences.
