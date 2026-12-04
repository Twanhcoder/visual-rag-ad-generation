# Seeds and reference images

## `seeds_v1_v2_v3.csv`

One row per generated image used in the paper (2152 rows).

| Column | Meaning |
|---|---|
| `version` | Pipeline configuration (V1, V2, V3) |
| `variant` | `main` (IP-Adapter weight 0.3, `end_at` 0.8); `end_at_0.4`, `end_at_0.6` (Table 3); `weight_0.25`, `weight_0.20`, `weight_0.10` (weight sweep, V3 M3); `shared_seed` (V2 M1–M3 regenerated with the seed of M0 on the 42 common briefs, Sec. 2.5) |
| `brief_id` | Brief ID, 1–50 (see `briefs/`) |
| `condition` | M0 text only, M1 random reference, M2 top-1 retrieved, M3 top-3 MMR |
| `seed_index` | 1 or 2 |
| `seed` | Integer seed passed to the KSampler |

Seed policy: in V1 and V2 each condition has its own seed (`base + 100·brief + 10·condition + seed_index`);
in V3 the four conditions share the same seed per brief and seed index, and the `shared_seed` variant applies the
same rule to V2. M0 rows are the CFG 6.5 runs used in the paper.

## `reference_images_used.csv`

Reference images injected through IP-Adapter (1910 rows; 180 distinct Unsplash images, 195 distinct Pitt Ads images).
The same references are used for both seeds of a brief, so each brief/condition is listed once. `ref_rank` is 1 for M1 and M2 and 1–3 for M3.

| `bank` | `image_id` |
|---|---|
| `unsplash` | Image token of the Unsplash Lite Dataset 1.4.0 : the path of the dataset's `photo_image_url` (usually `photo-…`; a few older photos have other paths) |
| `pitt_ads` | File name in the Pitt Ads image dataset (Hussain et al., CVPR 2017), `folder/file.jpg` |

No images, captions, tags or other dataset content are redistributed. Unsplash Lite is used under the Unsplash Dataset Terms,
which prohibit redistribution; Pitt Ads is provided by its authors for research purposes without a stated licence.
To rebuild the references, obtain both datasets from their original sources and look up these identifiers.
