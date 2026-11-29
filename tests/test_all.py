"""Offline tests with a tiny randomly initialised SDXL (UNet, two CLIP text encoders, VAE) and a tiny CLIP built
locally: image collection, licence filter, crops, latent cache, LoRA training + resume, base-vs-LoRA generation,
CLIP checks, notebook steps."""
import json

import numpy as np
import pandas as pd
import pytest

from src.config import Config


def _clip_tokenizer(d):
    from transformers import CLIPTokenizer
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    chars = [chr(c) for c in cs]
    vocab = {c: i for i, c in enumerate(chars)}
    vocab.update({c + "</w>": i + len(chars) for i, c in enumerate(chars)})
    vocab["<|startoftext|>"], vocab["<|endoftext|>"] = len(vocab), len(vocab) + 1
    d.mkdir(parents=True, exist_ok=True)
    (d / "vocab.json").write_text(json.dumps(vocab))
    (d / "merges.txt").write_text("#version: 0.2\n")
    tok = CLIPTokenizer(str(d / "vocab.json"), str(d / "merges.txt"), model_max_length=77)
    tok.save_pretrained(d)
    return tok


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    import torch
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from transformers import (CLIPConfig, CLIPImageProcessor, CLIPModel, CLIPProcessor, CLIPTextConfig, CLIPTextModel,
                              CLIPTextModelWithProjection)
    root = tmp_path_factory.mktemp("tiny")
    torch.manual_seed(0)
    unet = UNet2DConditionModel(block_out_channels=(32, 64), layers_per_block=1, sample_size=32, in_channels=4,
                                out_channels=4, down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                                up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), attention_head_dim=(2, 4),
                                use_linear_projection=True, addition_embed_type="text_time", addition_time_embed_dim=8,
                                transformer_layers_per_block=(1, 1), projection_class_embeddings_input_dim=80,
                                cross_attention_dim=64)
    vae = AutoencoderKL(block_out_channels=[32, 64], in_channels=3, out_channels=3, latent_channels=4, sample_size=64,
                        down_block_types=["DownEncoderBlock2D"] * 2, up_block_types=["UpDecoderBlock2D"] * 2)
    tc = CLIPTextConfig(bos_token_id=0, eos_token_id=2, hidden_size=32, intermediate_size=37, num_attention_heads=4,
                        num_hidden_layers=2, pad_token_id=1, vocab_size=1000, projection_dim=32, hidden_act="gelu")
    tok = _clip_tokenizer(root / "tok")
    pipe = StableDiffusionXLPipeline(vae=vae, text_encoder=CLIPTextModel(tc), text_encoder_2=CLIPTextModelWithProjection(tc),
                                     tokenizer=tok, tokenizer_2=tok, unet=unet,
                                     scheduler=EulerDiscreteScheduler(beta_start=0.00085, beta_end=0.012,
                                                                      beta_schedule="scaled_linear", timestep_spacing="leading"))
    pipe.save_pretrained(root / "sdxl")
    cc = CLIPConfig(text_config=dict(hidden_size=32, intermediate_size=37, num_attention_heads=4, num_hidden_layers=2,
                                     vocab_size=1000, bos_token_id=0, eos_token_id=2, pad_token_id=1),
                    vision_config=dict(hidden_size=32, intermediate_size=37, num_attention_heads=4, num_hidden_layers=2,
                                       image_size=32, patch_size=8), projection_dim=16)
    CLIPModel(cc).save_pretrained(root / "clip")
    CLIPProcessor(image_processor=CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}),
                  tokenizer=tok).save_pretrained(root / "clip")
    return root


def _images(d, n=26):
    from PIL import Image
    d.mkdir(parents=True, exist_ok=True)
    r = np.random.default_rng(0)
    for i in range(n):
        small = r.integers(0, 255, (6, 9 if i % 3 == 0 else 6, 3)).astype(np.uint8)       # distinct block patterns
        Image.fromarray(small).resize((144 if i % 3 == 0 else 96, 96), 0).save(d / f"own_{i}.png")
    return d


def _cfg(tmp, tiny, **kw):
    base = dict(work_dir=str(tmp / "o"), own_dirs=[str(_images(tmp / "photos"))], commons_categories=(),
                min_side=64, resolution=64, min_images=10, captioner="none", base_model=str(tiny / "sdxl"),
                base_variant="", vae="", rank=4, max_steps=6, ckpt_every=2, clip_model=str(tiny / "clip"),
                eval_prompts=("a tiger", "a boat"), eval_scales=(1.0,), eval_steps=2, eval_size=64,
                local_store=str(tmp / "bucket"))
    base.update(kw)
    return Config(**base)


def test_licence_filter_and_crops():
    from PIL import Image
    from src.data import crops, licence_ok
    ok = ("cc0", "cc by", "cc-by", "cc by-sa", "cc-by-sa", "public domain", "pd")
    assert licence_ok("CC BY-SA 4.0", ok) and licence_ok("Public domain", ok) and licence_ok("CC0", ok)
    assert not licence_ok("CC BY-NC-SA 4.0", ok) and not licence_ok("CC BY-ND 2.0", ok) and not licence_ok("", ok)
    c = crops(Image.new("RGB", (300, 150)), 64, True)
    assert len(c) == 3 and all(x.size == (64, 64) for x in c)


@pytest.mark.parametrize("mode", ["run", "notebook"])
def test_pipeline(tmp_path, tiny, mode):
    from src.pipeline import run
    cfg = _cfg(tmp_path, tiny)
    s = run(cfg) if mode == "run" else _steps(cfg)
    o = tmp_path / "o"
    clip = pd.DataFrame(s["clip"]).set_index("system")
    assert {"SDXL base + prompt", "LoRA x1"} <= set(clip.index)
    assert (o / "model" / "rickshaw_lora.pth").exists() and list((o / "model" / "lora").glob("*.safetensors"))
    assert (o / "report" / "figures" / "base_vs_lora.jpg").exists() and (o / "report" / "CREDITS.md").exists()
    assert list((tmp_path / "bucket").rglob("last.pt")) and list((tmp_path / "bucket").rglob("images.tar"))


def test_resume_and_pause(tmp_path, tiny):
    from src.pipeline import run
    from src.sdxl import history
    s = run(_cfg(tmp_path, tiny, stop_after_steps=2))
    assert s["status"].startswith("paused")
    run(_cfg(tmp_path, tiny, work_dir=str(tmp_path / "o2")))            # new session, same bucket
    h = history(tmp_path / "o2" / "lora_train")
    assert list(h.step) == [2, 4, 6] and list(h.source) == ["checkpoint", "this session", "this session"]


def test_saved_lora_loads(tmp_path, tiny):
    import torch
    from src.pipeline import run
    from src.sdxl import generate, pipeline
    cfg = _cfg(tmp_path, tiny)
    run(cfg)
    pipe = pipeline(cfg, torch.device("cpu"), tmp_path / "o" / "model" / "lora")
    im = generate(pipe, "rkshwart style rickshaw painting, a cat", 0, cfg, scale=0.8)
    assert im.size == (64, 64)


def _steps(cfg, **kw):
    import sys
    from pathlib import Path as _P
    root = _P(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    from nbsteps import exec_steps
    return exec_steps(root / "src" / "pipeline.py", cfg, **kw)["result"]
