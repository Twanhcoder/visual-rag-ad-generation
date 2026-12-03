# ComfyUI Workflow Notes

These files are ComfyUI API-format workflow templates for the Visual RAG experiment.

## Files

- `sdxl_text_only.json`: M0 baseline, SDXL text-only, ComfyUI core nodes only.
- `sdxl_ip_adapter.json`: M1/M2/M3, SDXL with one IP-Adapter reference image.

## Required Local Models

Already present:

- `ComfyUI/models/checkpoints/sd_xl_base_1.0.safetensors`

Required for `sdxl_ip_adapter.json`:

- Install the ComfyUI IP-Adapter custom node package, commonly `ComfyUI_IPAdapter_plus`.
- Put an SDXL IP-Adapter model at:
  - `ComfyUI/models/ipadapter/ip-adapter_sdxl_vit-h.safetensors`
- Put the matching CLIP Vision model at:
  - `ComfyUI/models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors`

If your installed IP-Adapter node package exposes different class names or input names,
export a working IP-Adapter workflow from ComfyUI in API format and keep the same node
roles listed below.

## Patch Points For `run_pipeline.py`

### `sdxl_text_only.json`

- Positive prompt: node `2`, input `text`
- Negative prompt: node `3`, input `text`
- Width: node `4`, input `width`
- Height: node `4`, input `height`
- Seed: node `5`, input `seed`
- Save prefix: node `7`, input `filename_prefix`

### `sdxl_ip_adapter.json`

- Positive prompt: node `2`, input `text`
- Negative prompt: node `3`, input `text`
- Reference image: node `4`, input `image`
- Width: node `8`, input `width`
- Height: node `8`, input `height`
- Seed: node `9`, input `seed`
- Save prefix: node `11`, input `filename_prefix`

## M3 Top-K Handling

This IP-Adapter workflow accepts one reference image. For the first runnable version,
`run_pipeline.py` can use the first M3 reference path (`brief_001_1.jpg`).

For a stricter M3 implementation, use one of these extensions:

- Generate a collage/contact sheet from the 3 retrieved references and pass that single image to node `4`.
- Export a multi-reference IP-Adapter workflow with multiple `LoadImage` nodes and combined embeddings.

## Runner Commands

Start ComfyUI first:

```bash
cd ComfyUI
/opt/homebrew/Caskroom/miniconda/base/envs/ragimg/bin/python main.py --listen 127.0.0.1 --port 8188
```

Check selected jobs without contacting ComfyUI:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/ragimg/bin/python generation/run_pipeline.py --dry-run --limit 4
```

Run two text-only jobs first:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/ragimg/bin/python generation/run_pipeline.py --conditions M0_text_only --limit 2
```

After IP-Adapter dependencies are confirmed, run one reference-image job:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/ragimg/bin/python generation/run_pipeline.py --conditions M2_top1 --limit 1
```

Generated files are copied into:

```text
outputs/generated/<condition>/
```

Run metadata is appended to:

```text
outputs/experiment_log.jsonl
```
