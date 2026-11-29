---
base_model: stabilityai/stable-diffusion-xl-base-1.0
library_name: diffusers
tags: [lora, sdxl, text-to-image, rickshaw-art, bangladesh, folk-art]
license: openrail++
instance_prompt: "{trigger} style rickshaw painting"
---
# SDXL LoRA — Bangladeshi rickshaw-painting style

Trigger: `{trigger} style rickshaw painting, <subject>`. Trained only on images the author owns / has permission for
and on freely licensed Wikimedia Commons files (CC0, CC BY, CC BY-SA, public domain) — see `CREDITS.md`.

```python
from diffusers import StableDiffusionXLPipeline
import torch
pipe = StableDiffusionXLPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16).to("cuda")
pipe.load_lora_weights("<this repo>")
pipe("{trigger} style rickshaw painting, a royal Bengal tiger", num_inference_steps=25).images[0]
```
Files: `pytorch_lora_weights.safetensors` (diffusers), `rickshaw_lora.pth` (raw PEFT state dict + metadata), `samples/`.
Base-vs-LoRA comparison and CLIP checks (style, prompt, memorisation): `results/REPORT.md` in the GitHub repo.

Respect the living tradition: credit rickshaw painters, do not present generated images as hand-painted work.
