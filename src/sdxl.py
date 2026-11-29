"""SDXL helpers: captions (BLIP), pre-computed latents + text embeddings (cached), LoRA training (resumable),
image generation with / without the LoRA."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

log = logging.getLogger(__name__)
LORA_TARGETS = ["to_k", "to_q", "to_v", "to_out.0"]


def _dt(cuda):
    return torch.float16 if cuda else torch.float32


def _tdt(dt):
    """dtype keyword for transformers models (renamed to `dtype` in transformers 4.56)."""
    import transformers
    from packaging.version import Version
    return {"dtype": dt} if Version(transformers.__version__) >= Version("4.56") else {"torch_dtype": dt}


def _variant(cfg):
    return cfg.base_variant or None


# ------------------------------------------------------------------ captions
def captions(cfg, df: pd.DataFrame, img_dir: Path, device) -> list[str]:
    """One caption per crop: "<trigger> style rickshaw painting, <BLIP caption>"."""
    pre = f"{cfg.trigger} style rickshaw painting"
    if cfg.captioner in ("", "none"):
        return [pre for _ in range(len(df))]
    from PIL import Image
    from transformers import BlipForConditionalGeneration, BlipProcessor
    proc = BlipProcessor.from_pretrained(cfg.captioner)
    m = BlipForConditionalGeneration.from_pretrained(cfg.captioner).to(device).eval()
    if device.type == "cuda":
        m = m.half()
    out = []
    for b in range(0, len(df), 16):
        ims = [Image.open(img_dir / f).convert("RGB").resize((384, 384)) for f in df.file.iloc[b:b + 16]]
        x = proc(images=ims, text=["a painting of"] * len(ims), return_tensors="pt").to(device)
        if device.type == "cuda":
            x["pixel_values"] = x["pixel_values"].half()
        with torch.no_grad():
            ids = m.generate(**x, max_new_tokens=30)
        out += [proc.decode(i, skip_special_tokens=True).strip() for i in ids]
    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return [f"{pre}, {c}" for c in out]


# ------------------------------------------------------------------ encoding cache
def _encoders(cfg, device):
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    kw = dict(variant=_variant(cfg)) if cfg.base_variant else {}
    dt = _dt(device.type == "cuda")
    t1 = CLIPTokenizer.from_pretrained(cfg.base_model, subfolder="tokenizer")
    t2 = CLIPTokenizer.from_pretrained(cfg.base_model, subfolder="tokenizer_2")
    e1 = CLIPTextModel.from_pretrained(cfg.base_model, subfolder="text_encoder", **_tdt(dt), **kw).to(device).eval()
    e2 = CLIPTextModelWithProjection.from_pretrained(cfg.base_model, subfolder="text_encoder_2", **_tdt(dt),
                                                     **kw).to(device).eval()
    return (t1, e1), (t2, e2)


@torch.no_grad()
def encode_text(encs, prompts, device):
    embeds, pooled = [], None
    for tok, enc in encs:
        ids = tok(prompts, padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids.to(device)
        o = enc(ids, output_hidden_states=True)
        embeds.append(o.hidden_states[-2])
        pooled = o[0]                                   # text_embeds of the projection encoder (the second one)
    return torch.cat(embeds, -1), pooled


def build_cache(cfg, df, caps, img_dir: Path, out: Path, store, device):
    """Latents (with horizontal flips) + text embeddings for every training crop. Cached locally and in the bucket."""
    fp = hashlib.sha1((json.dumps([cfg.base_model, cfg.vae, cfg.resolution]) + "".join(df.file) + "".join(caps))
                      .encode()).hexdigest()[:10]
    f = out / f"cache_{fp}.pt"
    key = f"data/{f.name}"
    if not f.exists() and store is not None and store.get(key, f):
        log.info("latent/text cache restored from bucket")
    if f.exists():
        return torch.load(f, map_location="cpu", weights_only=False)
    from diffusers import AutoencoderKL
    from PIL import Image
    dt = _dt(device.type == "cuda")
    encs = _encoders(cfg, device)
    pe, pp = encode_text(encs, caps, device)
    ee, ep = encode_text(encs, [""], device)
    for _, e in encs:
        e.to("cpu")
    del encs
    vae = (AutoencoderKL.from_pretrained(cfg.vae, torch_dtype=dt) if cfg.vae else
           AutoencoderKL.from_pretrained(cfg.base_model, subfolder="vae", torch_dtype=dt)).to(device).eval()
    lat = []
    with torch.no_grad():
        for name in df.file:
            x = torch.from_numpy(np.asarray(Image.open(img_dir / name).convert("RGB"), np.float32) / 127.5 - 1)
            x = x.permute(2, 0, 1)[None].to(device, dt)
            x = torch.cat([x, torch.flip(x, [3])])
            z = vae.encode(x).latent_dist.sample(generator=torch.Generator(device).manual_seed(0))
            lat.append((z * vae.config.scaling_factor).to(torch.float16).cpu())
    del vae
    if device.type == "cuda":
        torch.cuda.empty_cache()
    r = cfg.resolution
    cache = dict(latents=torch.stack(lat), embeds=pe.to(torch.float16).cpu(), pooled=pp.to(torch.float16).cpu(),
                 empty_embeds=ee.to(torch.float16).cpu(), empty_pooled=ep.to(torch.float16).cpu(),
                 time_ids=torch.tensor([r, r, 0, 0, r, r], dtype=torch.float32), captions=list(caps))
    torch.save(cache, f)
    if store is not None:
        store.put(f, key)
    return cache


# ------------------------------------------------------------------ LoRA training
def _save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(cfg, cache, out_dir: Path, store=None, device=None):
    """-> LoRA folder (diffusers format) or None if paused by `stop_after_steps`."""
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    kw = dict(variant=_variant(cfg)) if cfg.base_variant else {}
    unet = UNet2DConditionModel.from_pretrained(cfg.base_model, subfolder="unet", torch_dtype=_dt(cuda), **kw)
    unet.requires_grad_(False)
    unet.to(device)
    unet.enable_gradient_checkpointing()
    unet.add_adapter(LoraConfig(r=cfg.rank, lora_alpha=cfg.rank, init_lora_weights="gaussian", target_modules=LORA_TARGETS))
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler(enabled=cuda)
    sched = DDPMScheduler.from_pretrained(cfg.base_model, subfolder="scheduler")
    ac = sched.alphas_cumprod.to(device)
    n = cache["latents"].shape[0]
    fp = hashlib.sha1(json.dumps(dict(b=cfg.base_model, r=cfg.rank, lr=cfg.lr, s=cfg.seed, n=n, bs=cfg.batch_size,
                                      res=cfg.resolution, g=cfg.snr_gamma, cd=cfg.caption_dropout,
                                      c=hashlib.sha1("".join(cache["captions"]).encode()).hexdigest()),
                                 sort_keys=True).encode()).hexdigest()[:8]
    key = f"ckpt/{cfg.run_name}-{fp}/last.pt"
    local = out_dir / "last.pt"
    step, hist = 0, []
    if not local.exists() and store is not None and store.get(key, local):
        log.info("RESUME: LoRA checkpoint downloaded from %s", store.uri(key))
    if local.exists():
        ck = torch.load(local, map_location=device, weights_only=False)
        set_peft_model_state_dict(unet, ck["lora"])
        opt.load_state_dict(ck["optim"]); scaler.load_state_dict(ck["scaler"])
        step, hist = ck["step"], ck["history"]
        log.info("loaded checkpoint: %d of %d steps done", step, cfg.max_steps)
    for h in hist:
        h["source"] = "checkpoint"
    lat, emb, pool = cache["latents"], cache["embeds"], cache["pooled"]
    tid = cache["time_ids"].to(device)
    unet.train()
    t0, run, k, here = time.time(), 0.0, 0, 0
    w = max(1, int(0.05 * cfg.max_steps))
    while step < cfg.max_steps:
        g = torch.Generator().manual_seed(cfg.seed * 100003 + step)            # step-seeded -> exact resume
        idx = torch.randint(n, (cfg.batch_size,), generator=g)
        flip = torch.randint(2, (cfg.batch_size,), generator=g)
        x0 = lat[idx, flip].to(device, torch.float32)
        e, p = emb[idx].to(device), pool[idx].to(device)
        drop = torch.rand(cfg.batch_size, generator=g) < cfg.caption_dropout
        if drop.any():
            e[drop.to(device)] = cache["empty_embeds"].to(device)
            p[drop.to(device)] = cache["empty_pooled"].to(device)
        noise = torch.randn(x0.shape, generator=g).to(device)
        t = torch.randint(0, sched.config.num_train_timesteps, (cfg.batch_size,), generator=g).to(device)
        xt = sched.add_noise(x0, noise, t)
        target = noise if sched.config.prediction_type == "epsilon" else sched.get_velocity(x0, noise, t)
        for gr in opt.param_groups:
            gr["lr"] = cfg.lr * min(1.0, (step + 1) / w)
        with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
            pred = unet(xt.to(_dt(cuda)), t, encoder_hidden_states=e.to(_dt(cuda)),
                        added_cond_kwargs={"text_embeds": p.to(_dt(cuda)), "time_ids": tid.expand(cfg.batch_size, -1).to(_dt(cuda))}).sample
        mse = ((pred.float() - target) ** 2).mean(dim=(1, 2, 3))
        if cfg.snr_gamma:
            snr = ac[t] / (1 - ac[t])
            wt = torch.minimum(snr, torch.full_like(snr, cfg.snr_gamma)) / snr
            if sched.config.prediction_type == "v_prediction":
                wt = wt * snr / (snr + 1)
            mse = mse * wt
        loss = mse.mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1; here += 1
        run += loss.item(); k += 1
        stop = bool(cfg.stop_after_steps) and here >= cfg.stop_after_steps and step < cfg.max_steps
        if step % cfg.ckpt_every == 0 or step == cfg.max_steps or stop:
            hist.append(dict(step=step, loss=run / k, sec_per_step=round((time.time() - t0) / k, 2), source="this session"))
            log.info("LoRA step %d/%d loss %.4f (%.2f s/step)", step, cfg.max_steps, run / k, (time.time() - t0) / k)
            run, k, t0 = 0.0, 0, time.time()
            _save(local, dict(step=step, lora=get_peft_model_state_dict(unet), optim=opt.state_dict(),
                              scaler=scaler.state_dict(), history=hist))
            if store is not None:
                store.put(local, key)
        if stop:
            pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
            log.info("paused after %d steps this session (%d/%d); run again to continue", here, step, cfg.max_steps)
            return None
    pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
    from diffusers import StableDiffusionXLPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    sd = get_peft_model_state_dict(unet)
    lora_dir = out_dir / "lora"
    StableDiffusionXLPipeline.save_lora_weights(save_directory=str(lora_dir),
                                                unet_lora_layers=convert_state_dict_to_diffusers(sd),
                                                safe_serialization=True)
    torch.save({"unet_lora": {k: v.cpu() for k, v in sd.items()}, "rank": cfg.rank, "targets": LORA_TARGETS,
                "base_model": cfg.base_model, "trigger": cfg.trigger, "steps": step}, out_dir / "rickshaw_lora.pth")
    del unet
    if cuda:
        torch.cuda.empty_cache()
    return lora_dir


def history(out_dir) -> pd.DataFrame:
    f = Path(out_dir) / "history.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame({"info": ["no training history yet"]})


# ------------------------------------------------------------------ generation
def pipeline(cfg, device, lora_dir=None):
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline
    dt = _dt(device.type == "cuda")
    kw = dict(variant=_variant(cfg)) if cfg.base_variant else {}
    if cfg.vae:
        kw["vae"] = AutoencoderKL.from_pretrained(cfg.vae, torch_dtype=dt)
    pipe = StableDiffusionXLPipeline.from_pretrained(cfg.base_model, torch_dtype=dt, **kw).to(device)
    pipe.set_progress_bar_config(disable=True)
    if lora_dir is not None:
        pipe.load_lora_weights(str(lora_dir), adapter_name="rickshaw")
    return pipe


def generate(pipe, prompt, seed, cfg, scale=None, negative="photo, blurry, text, watermark, low quality"):
    if scale is not None and hasattr(pipe, "set_adapters"):
        pipe.set_adapters(["rickshaw"], adapter_weights=[scale])
    g = torch.Generator(device="cpu").manual_seed(seed)
    return pipe(prompt=prompt, negative_prompt=negative, num_inference_steps=cfg.eval_steps, guidance_scale=cfg.guidance,
                height=cfg.eval_size, width=cfg.eval_size, generator=g).images[0]


def styled(cfg, prompt):
    return f"{cfg.trigger} style rickshaw painting, {prompt}, vivid colours, bold outlines, floral border"


def plain(prompt):
    return f"colorful Bangladeshi rickshaw painting of {prompt}, folk art, vivid colours, bold outlines, floral border"
