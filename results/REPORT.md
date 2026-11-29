# Results — Rickshaw-art SDXL LoRA

Training data: 218 source images → 354 training crops at 1024 px
(15% of the source images held out). Only your own / permitted photos and freely licensed Wikimedia
Commons files are used — see [CREDITS.md](CREDITS.md).

| source | split | crops | source_images |
|---|---|---|---|
| commons | train | 354 | 182 |
| commons | val | 36 | 36 |

| licence | source_images |
|---|---|
| CC BY-SA 4.0 | 87 |
| CC BY-SA 2.0 | 38 |
| CC BY 2.0 | 36 |
| CC BY-SA 3.0 | 20 |
| Public domain | 14 |
| CC BY 3.0 | 11 |
| CC BY 4.0 | 7 |
| CC BY 2.5 | 2 |
| CC BY-SA 2.5 | 2 |
| CC0 | 1 |

LoRA: rank 16 on the attention layers of `stabilityai/stable-diffusion-xl-base-1.0`, 1200 steps, lr 0.0001,
trigger word `rkshwart`. Example captions: `rkshwart style rickshaw painting, a painting of a man driving a green tuk - tuk on a dirt road`; `rkshwart style rickshaw painting, a painting of two men sitting in a rickshaw on the street`; `rkshwart style rickshaw painting, a painting of a man sitting in the back of a truck talking on a cell phone`.

![loss](figures/loss.png)

## Base model vs LoRA (same prompts and seeds)
Columns: SDXL with a detailed rickshaw-art prompt (no LoRA) | LoRA x0.6 | LoRA x1

![grid](figures/base_vs_lora.jpg)

## CLIP checks
Style similarity to held-out real rickshaw art: **0.646 (base) → 0.672 (LoRA x1)**; prompt similarity 0.221 → 0.206; possible copies of training images: 0.

| system | images | style_sim | prompt_sim | max_nearest_train | near_copies |
|---|---|---|---|---|---|
| SDXL base + prompt | 8 | 0.646 | 0.221 | 0.810 | 0 |
| LoRA x0.6 | 8 | 0.661 | 0.210 | 0.814 | 0 |
| LoRA x1 | 8 | 0.672 | 0.206 | 0.864 | 0 |
| real held-out images (reference) | 36 | 0.862 | – | 0.972 | 3 |

`style_sim`: cosine similarity (CLIP ViT-L/14) to the mean embedding of the held-out real rickshaw paintings;
`prompt_sim`: similarity to "a picture of <subject>"; `near_copies`: generated images with similarity > 0.95 to
some training image.

---
Runtime 12.3 min on cuda. Rickshaw painting is the work of living folk artists: credit the
tradition, do not sell generated images as hand-painted work, and keep the licences of the training images.
