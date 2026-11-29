# Rickshaw Art Generator — SDXL LoRA 🛺🎨

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/rickshaw-art-lora/main/.github/health/badge.json)

New images in the style of Bangladeshi rickshaw painting (UNESCO intangible heritage, 2023): an SDXL LoRA trained
**only on images that may be used** — your own / permitted photos and freely licensed Wikimedia Commons files. The
project reports more than pretty pictures:

- **Clean, credited data.** Commons files are kept only with CC0 / CC BY / CC BY-SA / public-domain licences (NC and
  ND are rejected); author, licence and link of every file go to `CREDITS.md`. Duplicates are removed (dHash) and
  off-topic files dropped with a CLIP filter; wide or tall images also give side crops.
- **Cheap, resumable training.** BLIP captions with a trigger word, SDXL latents (with flips) and both text-encoder
  embeddings are computed once and cached in your bucket; the UNet LoRA (min-SNR loss, caption dropout) is
  checkpointed every 100 steps, and `stop_after_steps` splits training over several Kaggle sessions.
- **A fair comparison.** The same prompts and seeds with SDXL plus a careful rickshaw-art prompt (no LoRA) vs the
  LoRA at two strengths, in one grid.
- **Measured, not eyeballed.** CLIP similarity to *held-out* real rickshaw paintings (style), to the prompt subject
  (content kept), and to the nearest training image (memorisation / copy check).

## Run on Kaggle (~1 h on one T4)
1. Import `notebooks/kaggle_run.ipynb`. Set GPU T4 and Internet On.
2. Optional:
   - **Your photos:** upload them as a private Kaggle dataset, attach it, and set `own_dirs=["/kaggle/input/<name>"]`.
   - **Cache + checkpoints:** add the GCS add-on (Cloud Storage) and keep `project_id`. The bucket is created on
     first use; a stopped session resumes at the last checkpoint.
   - **Publishing:** add the `HF_TOKEN` secret and set `HF_USER`.
3. Run All. Then download `results_for_github.zip` and unzip it here as `results/` (generated samples, grid,
   tables, CREDITS.md; training images are never included).

## Streamlit demo (GPU)
```bash
pip install -r requirements.txt
MODEL_ID=HF_USER/sdxl-rickshaw-art-lora streamlit run app/streamlit_app.py      # or MODEL_ID=model/lora
```
Type a subject, set the LoRA strength, compare with the base model. As a Hugging Face Space, choose GPU hardware.

## Model files
- `rickshaw_lora.pth`: PEFT state dict + rank, target modules, trigger, base model.
- `lora/pytorch_lora_weights.safetensors`: diffusers format → `pipe.load_lora_weights(...)`.

## Results
See **[results/REPORT.md](results/REPORT.md)** (data table, loss curve, base-vs-LoRA grid, CLIP checks).

## Local / CI
```bash
python -m pytest -q             # tiny SDXL + tiny CLIP built offline: data, licence filter, cache, LoRA train + resume, generation, CLIP checks
python tools/build_notebook.py  # regenerate the Kaggle notebook after editing the code
```
CI: `move_to_.github/workflows/` → move to `.github/workflows/`.

## Data & licences
- Wikimedia Commons files: each file's own licence (see `CREDITS.md`); CC BY-SA images make derived datasets
  share-alike.
- SDXL base: CreativeML Open RAIL++-M. BLIP: BSD-3-Clause. CLIP: MIT.

**Limitation:** a few hundred training images at most; the LoRA learns colours, outlines and motifs, not the
craft. Rickshaw painting is a living folk art: credit the tradition and never sell generated images as hand-painted
work.
