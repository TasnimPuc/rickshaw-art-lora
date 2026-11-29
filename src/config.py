from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    seed: int = 42

    # --- data: only images you own or that are freely licensed ---
    own_dirs: list = field(default_factory=list)    # e.g. ["/kaggle/input/my-rickshaw-photos"] (your own / permitted)
    commons_categories: tuple = ("Rickshaw art", "Rickshaw art in Bangladesh", "Rickshaw painting",
                                 "Rickshaw painting of Bangladesh", "Decorated rickshaws", "Rickshaws in Bangladesh")
    commons_depth: int = 2                          # sub-category levels to follow
    commons_max_files: int = 1500
    allowed_licences: tuple = ("cc0", "cc by", "cc-by", "cc by-sa", "cc-by-sa", "public domain", "pd")
    min_side: int = 512
    clip_filter: bool = True                        # drop Commons images that do not look like rickshaw art
    clip_keep: float = 0.5
    min_images: int = 20
    val_frac: float = 0.15                          # held-out real images, used only to measure style
    resolution: int = 1024
    extra_crops: bool = True                        # wide/tall images also give side crops

    # --- captions ---
    captioner: str = "Salesforce/blip-image-captioning-large"   # "none" = generic captions
    trigger: str = "rkshwart"

    # --- SDXL LoRA ---
    base_model: str = "stabilityai/stable-diffusion-xl-base-1.0"
    base_variant: str = "fp16"
    vae: str = "madebyollin/sdxl-vae-fp16-fix"     # "" = the base model's VAE
    rank: int = 16
    lr: float = 1e-4
    max_steps: int = 1200
    batch_size: int = 1
    snr_gamma: float = 5.0
    caption_dropout: float = 0.05
    ckpt_every: int = 100
    stop_after_steps: int = 0                       # >0: pause after this many steps in one session

    # --- evaluation ---
    clip_model: str = "openai/clip-vit-large-patch14"
    eval_prompts: tuple = ("a royal Bengal tiger in a forest", "a peacock with spread feathers",
                           "a city bus on a busy street", "a portrait of a smiling woman", "a mosque with domes and a moon",
                           "a sailing boat on a river at sunset", "a cricket player hitting the ball",
                           "a pair of white swans on a lake")
    eval_scales: tuple = (0.6, 1.0)                 # LoRA strengths compared with the base model
    eval_steps: int = 25
    guidance: float = 6.5
    eval_size: int = 1024

    # --- outputs ---
    work_dir: str = "/kaggle/working/rickshaw"
    hub_model_repo: str = ""                        # e.g. "your-hf-user/sdxl-rickshaw-art-lora" (needs HF_TOKEN secret)
    hub_space_repo: str = ""                        # e.g. "your-hf-user/rickshaw-art-generator" (needs GPU hardware)
    hf_token_secret: str = "HF_TOKEN"

    # --- checkpoints in your GCS bucket -> resume after a crash ---
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "rickshaw-lora"
    run_name: str = "main"
    local_store: str = ""

    def to_dict(self):
        return asdict(self)
