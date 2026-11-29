"""images (own + freely licensed Commons) -> captions -> cached latents/text embeddings -> SDXL LoRA (resumable)
-> base vs LoRA images on fixed prompts/seeds -> CLIP style / prompt / memorisation checks -> .pth + report."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import torch

from . import data, evaluate, report, sdxl
from .config import Config
from .sdxl import history

log = logging.getLogger("rickshaw")


def _hf_token(cfg):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(cfg.hf_token_secret)
    except Exception:
        return os.environ.get(cfg.hf_token_secret)


def run(cfg: Config) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock", "matplotlib", "PIL", "diffusers",
                  "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for d in ("figures", "model", "report", "tables", "samples"):
        (out / d).mkdir(parents=True, exist_ok=True)
    store = None
    if cfg.project_id or cfg.local_store:
        from .store import make_store
        store = make_store(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # %% Training images | Your own / permitted photos (cfg.own_dirs) + freely licensed Wikimedia Commons files only (CC0 / CC BY / CC BY-SA / public domain; NC and ND are rejected). Duplicates and off-topic files are removed; 15 % of the source images are held out to measure style.
    # show: imgs.groupby(["source", "split"]).agg(crops=("file", "count"), source_images=("sid", "nunique"))
    # show: imgs.drop_duplicates("sid").licence.value_counts().rename("source images").to_frame().T
    imgs = data.collect(cfg, out, store, device)
    if imgs.sid.nunique() < cfg.min_images:
        return {"status": f"only {imgs.sid.nunique()} usable images (< {cfg.min_images}); add your own photos via cfg.own_dirs"}
    (out / "report").mkdir(exist_ok=True)
    (out / "report" / "CREDITS.md").write_text(data.credits(imgs), encoding="utf-8")
    img_dir = out / "data" / "img"
    tr = imgs[imgs.split == "train"].reset_index(drop=True)
    va = imgs[imgs.split == "val"].reset_index(drop=True)

    # %% Captions + latent cache | BLIP describes each crop ("<trigger> style rickshaw painting, a painting of ..."); SDXL latents (with flips) and both text-encoder embeddings are computed once and cached in the bucket, so training never loads the VAE or text encoders.
    # show: pd.DataFrame({"file": tr.file.head(6), "caption": caps[:6]})
    cap_f = out / "data" / "captions.json"
    if not cap_f.exists() and store is not None:
        store.get("data/captions.json", cap_f)
    caps = json.loads(cap_f.read_text()) if cap_f.exists() else None
    if caps is None or len(caps) != len(tr):
        caps = sdxl.captions(cfg, tr, img_dir, device)
        cap_f.write_text(json.dumps(caps, ensure_ascii=False))
        if store is not None:
            store.put(cap_f, "data/captions.json")
    cache = sdxl.build_cache(cfg, tr, caps, img_dir, out / "data", store, device)

    # %% Train the LoRA (resumable) | Rank-r LoRA on the SDXL UNet attention layers, min-SNR loss weighting, caption dropout. Every few steps the full state goes to the bucket; set cfg.stop_after_steps to split training over sessions.
    # show: history(out / "lora_train").tail(12)
    lora_dir = sdxl.train(cfg, cache, out / "lora_train", store, device)
    if lora_dir is None:
        return {"status": "paused: LoRA checkpoint saved to the bucket - Run All again to continue"}
    del cache

    # %% Base vs LoRA | The same prompts and seeds: SDXL with a careful rickshaw-art prompt (no LoRA) vs the LoRA at two strengths.
    # show: gen_df.head(12)
    from PIL import Image
    pipe = sdxl.pipeline(cfg, device, lora_dir)
    rows, gen_imgs, grid_rows = [], [], []
    for i, p in enumerate(cfg.eval_prompts):
        cols = []
        pipe.disable_lora()
        im = sdxl.generate(pipe, sdxl.plain(p), i, cfg)
        cols.append(im); rows.append(dict(prompt=p, system="SDXL base + prompt", scale=0.0)); gen_imgs.append(im)
        pipe.enable_lora()
        for sc in cfg.eval_scales:
            im = sdxl.generate(pipe, sdxl.styled(cfg, p), i, cfg, scale=sc)
            cols.append(im); rows.append(dict(prompt=p, system=f"LoRA x{sc:g}", scale=sc)); gen_imgs.append(im)
        for c, im in zip(["base"] + [f"lora{sc:g}" for sc in cfg.eval_scales], cols):
            im.save(out / "samples" / f"p{i}_{c}.jpg", quality=92)
        grid_rows.append((p, cols))
    del pipe
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gen_df = pd.DataFrame(rows)
    evaluate.grid(grid_rows, out / "figures" / "base_vs_lora.jpg")

    # %% CLIP checks | style_sim = closeness to the held-out real rickshaw paintings, prompt_sim = subject kept, nearest_train_sim > 0.95 = possible copy of a training image.
    # show: clip_summary
    clip = evaluate.Clip(cfg.clip_model, device)
    load = lambda d: [Image.open(img_dir / f).convert("RGB") for f in d.drop_duplicates("sid").file]
    per_img, clip_summary = evaluate.score(clip, gen_df, gen_imgs, load(tr), load(va))
    del clip
    per_img.to_csv(out / "tables" / "clip_per_image.csv", index=False)
    clip_summary.to_csv(out / "tables" / "clip_summary.csv", index=False)

    # %% Export + report | LoRA (`.pth` + diffusers `.safetensors`), samples, tables, credits, report; optional Hub upload; copy to the bucket.
    md = out / "model"
    import shutil
    shutil.copy(out / "lora_train" / "rickshaw_lora.pth", md / "rickshaw_lora.pth")
    shutil.copytree(lora_dir, md / "lora", dirs_exist_ok=True)
    report.loss_plot(history(out / "lora_train"), out / "figures" / "loss.png")
    summary = dict(images=imgs.groupby(["source", "split"]).size().reset_index(name="n").to_dict("records"),
                   source_images=int(imgs.sid.nunique()), clip=clip_summary.to_dict("records"),
                   runtime_min=round((time.time() - t0) / 60, 1), device=str(device), config=cfg.to_dict())
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=str, ensure_ascii=False))
    report.build(out, summary, imgs, clip_summary, caps)
    tok_hf = _hf_token(cfg)
    if tok_hf and (cfg.hub_model_repo or cfg.hub_space_repo):
        from .hub import push_all
        summary["hub"] = push_all(cfg, out, tok_hf)
    if store is not None:
        store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
        store.put(md / "rickshaw_lora.pth", f"runs/{cfg.run_name}/model/rickshaw_lora.pth")
    log.info("DONE in %.1f min | style_sim %s", summary["runtime_min"],
             dict(zip(clip_summary.system, clip_summary.style_sim.round(3))))
    return summary
