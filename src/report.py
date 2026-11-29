from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def _t(df):
    f = lambda v: "–" if isinstance(v, float) and np.isnan(v) else (f"{v:.3f}" if isinstance(v, float) else
                                                                    str(v).replace("|", "/"))
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def loss_plot(h, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if "step" not in h:
        return
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(h.step, h.loss, "o-", ms=3)
    ax.set_xlabel("step"); ax.set_ylabel("training loss (min-SNR weighted)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def build(out: Path, s, imgs, clip_summary, caps) -> str:
    rep = out / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    (rep / "samples").mkdir(exist_ok=True)
    for f in list((out / "figures").glob("*.png")) + list((out / "figures").glob("*.jpg")):
        shutil.copy(f, rep / "figures" / f.name)
    for f in (out / "samples").glob("*.jpg"):                       # generated images only (never training images)
        shutil.copy(f, rep / "samples" / f.name)
    cfg = s["config"]
    data_t = imgs.groupby(["source", "split"]).agg(crops=("file", "count"), source_images=("sid", "nunique")).reset_index()
    lic = imgs.drop_duplicates("sid").licence.value_counts().rename_axis("licence").reset_index(name="source_images")
    c = clip_summary.set_index("system")
    base, best = "SDXL base + prompt", f"LoRA x{max(cfg['eval_scales']):g}"
    line = ""
    if base in c.index and best in c.index:
        line = (f"Style similarity to held-out real rickshaw art: **{c.loc[base, 'style_sim']:.3f} (base) → "
                f"{c.loc[best, 'style_sim']:.3f} ({best})**; prompt similarity {c.loc[base, 'prompt_sim']:.3f} → "
                f"{c.loc[best, 'prompt_sim']:.3f}; possible copies of training images: {int(c.loc[best, 'near_copies'])}.")
    md = f"""# Results — Rickshaw-art SDXL LoRA

Training data: {s['source_images']} source images → {len(imgs[imgs.split == 'train'])} training crops at {cfg['resolution']} px
({cfg['val_frac']:.0%} of the source images held out). Only your own / permitted photos and freely licensed Wikimedia
Commons files are used — see [CREDITS.md](CREDITS.md).

{_t(data_t)}

{_t(lic)}

LoRA: rank {cfg['rank']} on the attention layers of `{cfg['base_model']}`, {cfg['max_steps']} steps, lr {cfg['lr']},
trigger word `{cfg['trigger']}`. Example captions: {"; ".join(f"`{x}`" for x in caps[:3])}.

![loss](figures/loss.png)

## Base model vs LoRA (same prompts and seeds)
Columns: SDXL with a detailed rickshaw-art prompt (no LoRA) | {' | '.join(f'LoRA x{x:g}' for x in cfg['eval_scales'])}

![grid](figures/base_vs_lora.jpg)

## CLIP checks
{line}

{_t(clip_summary)}

`style_sim`: cosine similarity (CLIP ViT-L/14) to the mean embedding of the held-out real rickshaw paintings;
`prompt_sim`: similarity to "a picture of <subject>"; `near_copies`: generated images with similarity > 0.95 to
some training image.

---
Runtime {s['runtime_min']} min on {s['device']}. Rickshaw painting is the work of living folk artists: credit the
tradition, do not sell generated images as hand-painted work, and keep the licences of the training images.
"""
    (rep / "REPORT.md").write_text(md, encoding="utf-8")
    return md
