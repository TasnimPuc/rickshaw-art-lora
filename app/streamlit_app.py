"""Streamlit: generate rickshaw-painting-style images with SDXL + the LoRA (needs a GPU for reasonable speed).

    MODEL_ID=your-hf-user/sdxl-rickshaw-art-lora streamlit run app/streamlit_app.py     # or MODEL_ID=model/lora
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(p))

import streamlit as st
import torch

from src import sdxl

MODEL_ID = os.environ.get("MODEL_ID", "model/lora")
BASE = os.environ.get("BASE_MODEL", "stabilityai/stable-diffusion-xl-base-1.0")
TRIGGER = os.environ.get("TRIGGER", "rkshwart")
st.set_page_config(page_title="রিকশা আর্ট জেনারেটর", page_icon="🛺", layout="wide")


@st.cache_resource
def load():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lora = MODEL_ID
    if not os.path.exists(lora):
        from huggingface_hub import snapshot_download
        lora = snapshot_download(MODEL_ID, allow_patterns=["*.safetensors"])
    cfg = SimpleNamespace(base_model=BASE, base_variant="fp16" if dev.type == "cuda" else "",
                          vae="madebyollin/sdxl-vae-fp16-fix" if dev.type == "cuda" else "", trigger=TRIGGER,
                          eval_steps=25, guidance=6.5, eval_size=1024)
    return sdxl.pipeline(cfg, dev, lora), cfg, dev


st.title("🛺 রিকশা-চিত্র স্টাইলে নতুন ছবি")
st.caption("বাংলাদেশের রিকশা-পেইন্টিং ঐতিহ্যকে শ্রদ্ধা জানিয়ে বানানো গবেষণা ডেমো — ছবিগুলো হাতে আঁকা শিল্পকর্ম হিসেবে বিক্রি করবেন না।")
pipe, cfg, dev = load()
if dev.type != "cuda":
    st.warning("GPU পাওয়া যায়নি — CPU-তে একটি ছবি বানাতে অনেক মিনিট লাগবে।")
prompt = st.text_input("কী আঁকবে? (ইংরেজিতে লিখলে ভালো)", "a royal Bengal tiger under a full moon")
c1, c2, c3, c4 = st.columns(4)
scale = c1.slider("LoRA শক্তি", 0.0, 1.2, 1.0, 0.1)
steps = c2.slider("ধাপ", 10, 40, 25)
seed = c3.number_input("seed", 0, 10_000, 7)
size = c4.selectbox("সাইজ", [1024, 768], index=0)
compare = st.checkbox("LoRA ছাড়া বেস মডেলের সাথে তুলনা", value=True)
if st.button("ছবি বানাও", type="primary"):
    cfg.eval_steps, cfg.eval_size = steps, size
    cols = st.columns(2 if compare else 1)
    with st.spinner("আঁকা হচ্ছে..."):
        pipe.enable_lora()
        im = sdxl.generate(pipe, sdxl.styled(cfg, prompt), int(seed), cfg, scale=scale)
        cols[0].image(im, caption=f"LoRA x{scale:g}", use_container_width=True)
        if compare:
            pipe.disable_lora()
            cols[1].image(sdxl.generate(pipe, sdxl.plain(prompt), int(seed), cfg), caption="SDXL বেস (শুধু প্রম্পট)",
                          use_container_width=True)
