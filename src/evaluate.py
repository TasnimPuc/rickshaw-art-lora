"""CLIP-based checks of the generated images: does the LoRA move images towards the held-out real rickshaw art
(style), does it keep the subject of the prompt (content), and does it copy training images (memorisation)?"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch


class Clip:
    def __init__(self, model_id, device):
        from transformers import CLIPModel, CLIPProcessor
        self.m = CLIPModel.from_pretrained(model_id).to(device).eval()
        self.p = CLIPProcessor.from_pretrained(model_id)
        self.device = device

    @torch.no_grad()
    def images(self, ims, bs=16):
        out = []
        for b in range(0, len(ims), bs):
            x = self.p(images=ims[b:b + bs], return_tensors="pt").to(self.device)
            f = self.m.get_image_features(**x)
            f = f if torch.is_tensor(f) else f.pooler_output
            out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def texts(self, ts):
        x = self.p(text=list(ts), return_tensors="pt", padding=True, truncation=True).to(self.device)
        f = self.m.get_text_features(**x)
        f = f if torch.is_tensor(f) else f.pooler_output
        return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()


def score(clip, gen: pd.DataFrame, gen_imgs, train_imgs, val_imgs):
    """gen: rows (prompt, system, scale). Returns per-image table and per-system summary."""
    g = clip.images(gen_imgs)
    tr = clip.images(train_imgs)
    va = clip.images(val_imgs) if len(val_imgs) else tr
    cen = va.mean(0); cen /= np.linalg.norm(cen)
    t = clip.texts([f"a picture of {p}" for p in gen.prompt])
    df = gen.copy()
    df["style_sim"] = g @ cen                                       # closeness to held-out real rickshaw art
    df["prompt_sim"] = (g * t).sum(1)                               # subject of the prompt still there
    df["nearest_train_sim"] = (g @ tr.T).max(1)                     # memorisation check
    summ = df.groupby(["system"], sort=False).agg(images=("prompt", "count"), style_sim=("style_sim", "mean"),
                                                  prompt_sim=("prompt_sim", "mean"),
                                                  max_nearest_train=("nearest_train_sim", "max"),
                                                  near_copies=("nearest_train_sim", lambda v: int((v > 0.95).sum())))
    ref = dict(images=len(va), style_sim=float((va @ cen).mean()), prompt_sim=np.nan,
               max_nearest_train=float((va @ tr.T).max(1).max()), near_copies=int(((va @ tr.T).max(1) > 0.95).sum()))
    summ.loc["real held-out images (reference)"] = ref
    return df, summ.reset_index()


def grid(rows, path, tile=320):
    """rows: list of (prompt, [PIL images per column]) ; columns labelled in the caller's order."""
    from PIL import Image, ImageDraw
    if not rows:
        return
    cols = len(rows[0][1])
    W, H = tile * cols, (tile + 22) * len(rows)
    out = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(out)
    for r, (prompt, ims) in enumerate(rows):
        y = r * (tile + 22)
        d.text((4, y + 4), prompt[:90], fill="black")
        for c, im in enumerate(ims):
            out.paste(im.resize((tile, tile)), (c * tile, y + 22))
    out.save(path, quality=90)
