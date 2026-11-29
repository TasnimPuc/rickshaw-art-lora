"""Builds notebooks/kaggle_run.ipynb from the repo (self-contained). Run: python tools/build_notebook.py"""
from pathlib import Path

import sys

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbsteps import cells as step_cells  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

INTRO = """# Rickshaw Art Generator — SDXL LoRA (Kaggle)

**Before Run All:** GPU **T4** (one is enough) · Internet **On**. Optional: Add-ons → Google Cloud Services → tick
**Cloud Storage** (images, latent cache and LoRA checkpoints go to your bucket → a stopped session resumes), and the
secret `HF_TOKEN` to publish the LoRA.

**Data rule:** only your own / permitted photos (attach them as a Kaggle dataset and list the folder in `own_dirs`)
and freely licensed Wikimedia Commons files (CC0 / CC BY / CC BY-SA / public domain, credits kept) are used.

Pipeline (~1 h on a T4): collect + filter images → BLIP captions → cached SDXL latents → LoRA training (checkpoint
every 100 steps) → base vs LoRA on fixed prompts → CLIP style / prompt / memorisation checks → `rickshaw_lora.pth` +
diffusers `.safetensors` + report."""

INSTALL = """!pip install -q -U diffusers peft accelerate "huggingface_hub>=1.3,<2.0" 2>&1 | tail -1
import importlib.metadata as md, torch
print({p: md.version(p) for p in ("torch", "diffusers", "transformers", "peft")},
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")"""

CONFIG = """import sys
sys.path.insert(0, "/kaggle/working/repo")
from src.config import Config

HF_USER = "YOUR_HF_USERNAME"          # <-- set to publish the LoRA (needs HF_TOKEN secret)
publish = HF_USER != "YOUR_HF_USERNAME"
cfg = Config(
    work_dir="/kaggle/working/rickshaw",
    own_dirs=[],                       # e.g. ["/kaggle/input/my-rickshaw-photos"]  (your own / permitted photos)
    project_id="mimic-cxr-training",   # GCS bucket for cache + checkpoints ("" to skip); created if missing
    max_steps=1200, rank=16,
    hub_model_repo=f"{HF_USER}/sdxl-rickshaw-art-lora" if publish else "",
)
if cfg.project_id:
    from src.gcp import check_access
    check_access(cfg.project_id, ("gcs",))"""

SHOW = """import re, shutil, glob
from IPython.display import Markdown, Image, display
rep = f"{cfg.work_dir}/report"
md = open(f"{rep}/REPORT.md", encoding="utf-8").read()
display(Markdown(re.sub(r"!\\[.*?\\]\\(figures/.*?\\)", "", md)))
for f in sorted(glob.glob(f"{rep}/figures/*.png")) + sorted(glob.glob(f"{rep}/figures/*.jpg")):
    display(Image(filename=f))
shutil.make_archive("/kaggle/working/results_for_github", "zip", rep)
print("Results zip  : /kaggle/working/results_for_github.zip -> unzip into the repo as results/")
print("Model files  :", sorted(glob.glob(f"{cfg.work_dir}/model/*")))"""


def main():
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_markdown_cell("## 1 · Setup"), nbf.v4.new_code_cell(INSTALL),
             nbf.v4.new_markdown_cell("## 2 · Project code\nThese cells write the package to `/kaggle/working/repo`. "
                                      "No need to edit them; the steps further down call this code."),
             nbf.v4.new_code_cell("!mkdir -p /kaggle/working/repo/src /kaggle/working/repo/app /kaggle/working/repo/space")]
    files = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "app").glob("*.py")) + sorted((ROOT / "space").glob("*"))
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/repo/{rel}\n" + f.read_text(encoding="utf-8")))
    cells += [nbf.v4.new_markdown_cell("## 3 · Config\nChange only this cell."), nbf.v4.new_code_cell(CONFIG)]
    steps, n = step_cells(ROOT / "src" / "pipeline.py", 4)
    cells += steps + [nbf.v4.new_markdown_cell(f"## {n} · Results report\nAggregate results only (safe for GitHub)."),
                      nbf.v4.new_code_cell(SHOW)]
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
    nbf.write(nb, ROOT / "notebooks" / "kaggle_run.ipynb")
    print("wrote notebooks/kaggle_run.ipynb")


if __name__ == "__main__":
    main()
