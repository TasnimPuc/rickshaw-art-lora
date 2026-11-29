"""Training images: your own / permitted photos + freely licensed Wikimedia Commons files (licence, author and
source kept for every file -> CREDITS.md). Duplicates removed (dHash), off-topic Commons files dropped (CLIP),
square crops at the training resolution, train / held-out split by source image."""
from __future__ import annotations

import hashlib
import html
import io
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "rickshaw-art-lora/1.0 (research project; https://github.com/) python-requests"}
EXT = (".jpg", ".jpeg", ".png", ".webp")
POS = ["a colorful hand-painted rickshaw painting", "Bangladeshi rickshaw art with flowers and birds",
       "a decorated cycle rickshaw with painted panels"]
NEG = ["a photo of a street with traffic", "a photo of a person", "a photo of a building", "a plain bicycle",
       "a map or a document", "a black and white photo"]


def _get(params, session):
    for i in range(4):
        try:
            r = session.get(API, params={**params, "format": "json"}, headers=UA, timeout=60)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(2 ** i)
    raise RuntimeError(f"Commons API failed for {params}")


def commons_files(categories, depth, max_files, session):
    seen_cat, files, queue = set(), [], [(f"Category:{c}", 0) for c in categories]
    while queue and len(files) < max_files:
        cat, d = queue.pop(0)
        if cat in seen_cat:
            continue
        seen_cat.add(cat)
        cont = {}
        while True:
            j = _get({"action": "query", "list": "categorymembers", "cmtitle": cat, "cmtype": "file|subcat",
                      "cmlimit": 500, **cont}, session)
            for m in j.get("query", {}).get("categorymembers", []):
                if m["ns"] == 14 and d < depth:
                    queue.append((m["title"], d + 1))
                elif m["ns"] == 6:
                    files.append(m["title"])
            if "continue" not in j:
                break
            cont = j["continue"]
    return list(dict.fromkeys(files))[:max_files]


def _clean(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()


def commons_info(titles, session, width=1536):
    rows = []
    for i in range(0, len(titles), 50):
        j = _get({"action": "query", "prop": "imageinfo", "titles": "|".join(titles[i:i + 50]),
                  "iiprop": "url|extmetadata|size|mime", "iiurlwidth": width}, session)
        for p in j.get("query", {}).get("pages", {}).values():
            ii = (p.get("imageinfo") or [{}])[0]
            em = ii.get("extmetadata", {})
            g = lambda k: _clean(em.get(k, {}).get("value", ""))
            rows.append(dict(source="commons", title=p.get("title", ""), url=ii.get("thumburl") or ii.get("url"),
                             page=ii.get("descriptionurl", ""), width=ii.get("width", 0), height=ii.get("height", 0),
                             mime=ii.get("mime", ""), licence=g("LicenseShortName"), licence_url=g("LicenseUrl"),
                             author=g("Artist")[:200], description=g("ImageDescription")[:300]))
    return pd.DataFrame(rows)


def licence_ok(lic, allowed):
    l = (lic or "").lower().replace("_", " ")
    if any(x in l for x in ("nc", "nd", "fair use", "non-free")):
        return False
    return any(a in l for a in allowed)


def dhash(img, size=8):
    g = np.asarray(img.convert("L").resize((size + 1, size), 1), np.int16)
    return int("".join("1" if v else "0" for v in (g[:, 1:] > g[:, :-1]).ravel()), 2)


def crops(img, res, extra):
    """Square crops (resized so the short side = res): centre, plus side crops for wide / tall images."""
    from PIL import Image
    w, h = img.size
    s = res / min(w, h)
    im = img.resize((max(res, round(w * s)), max(res, round(h * s))), Image.LANCZOS)
    W, H = im.size
    boxes = [((W - res) // 2, (H - res) // 2)]
    if extra and W / H > 1.4:
        boxes += [(0, 0), (W - res, 0)]
    if extra and H / W > 1.4:
        boxes += [(0, 0), (0, H - res)]
    return [im.crop((x, y, x + res, y + res)) for x, y in dict.fromkeys(boxes)]


def clip_scores(images, model_id, device):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    m = CLIPModel.from_pretrained(model_id).to(device).eval()
    proc = CLIPProcessor.from_pretrained(model_id)
    out = []
    for b in range(0, len(images), 16):
        x = proc(text=POS + NEG, images=images[b:b + 16], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            p = m(**x).logits_per_image.softmax(-1)[:, :len(POS)].sum(-1)
        out += p.cpu().tolist()
    del m
    return np.array(out)


def collect(cfg, work: Path, store=None, device="cpu"):
    """-> DataFrame of crops (file, source image id, split, licence ...). Cached as a tar in the bucket."""
    import tarfile

    from PIL import Image
    ddir = work / "data"
    meta_f, tar_f = ddir / "images.csv", ddir / "images.tar"
    if not meta_f.exists() and store is not None and store.get("data/images.tar", tar_f):
        with tarfile.open(tar_f) as t:
            t.extractall(ddir, filter="data")
        log.info("training images restored from bucket")
    if meta_f.exists():
        return pd.read_csv(meta_f)
    (ddir / "img").mkdir(parents=True, exist_ok=True)
    src = []
    for d in cfg.own_dirs:
        for p in sorted(Path(d).rglob("*")):
            if p.suffix.lower() in EXT:
                src.append(dict(source="own", title=p.name, path=str(p), licence="own / permitted", author="you",
                                page="", description=""))
    stats = {"own_found": len(src)}
    if cfg.commons_categories:
        import requests
        s = requests.Session()
        titles = commons_files(cfg.commons_categories, cfg.commons_depth, cfg.commons_max_files, s)
        info = commons_info(titles, s) if titles else pd.DataFrame()
        stats["commons_listed"] = len(info)
        if len(info):
            ok = info.mime.isin(["image/jpeg", "image/png"]) & (info[["width", "height"]].min(1) >= cfg.min_side) & \
                info.licence.map(lambda l: licence_ok(l, cfg.allowed_licences))
            stats["commons_licence_size_ok"] = int(ok.sum())
            for r in info[ok].itertuples(index=False):
                src.append(dict(r._asdict()))
    rows, hashes = [], []
    import requests
    sess = requests.Session()
    for i, r in enumerate(src):
        try:
            if r["source"] == "own":
                img = Image.open(r["path"]).convert("RGB")
            else:
                img = Image.open(io.BytesIO(sess.get(r["url"], headers=UA, timeout=60).content)).convert("RGB")
                time.sleep(0.05)
        except Exception as e:
            log.warning("skip %s (%s)", r.get("title"), type(e).__name__)
            continue
        if min(img.size) < cfg.min_side:
            continue
        h = dhash(img)
        if any(bin(h ^ o).count("1") <= 4 for o in hashes):
            continue
        hashes.append(h)
        sid = f"s{i:05d}"
        raw = ddir / "raw" / f"{sid}.jpg"
        raw.parent.mkdir(parents=True, exist_ok=True)
        img.save(raw, quality=95)
        rows.append(dict(r, raw=str(raw), thumb=img.resize((336, 336)), sid=sid))
    stats["after_dedupe"] = len(rows)
    if cfg.clip_filter and rows:
        com = [k for k, r in enumerate(rows) if r["source"] == "commons"]
        if com:
            sc = clip_scores([rows[k]["thumb"] for k in com], cfg.clip_model, device)
            for k, v in zip(com, sc):
                rows[k]["clip_rickshaw"] = float(v)
            rows = [r for r in rows if r["source"] != "commons" or r["clip_rickshaw"] >= cfg.clip_keep]
    stats["after_clip_filter"] = len(rows)
    rng = np.random.default_rng(cfg.seed)
    out = []
    for r in rows:
        split = "val" if rng.random() < cfg.val_frac else "train"
        r.pop("thumb")
        img = Image.open(r.pop("raw")).convert("RGB")
        for c, im in enumerate(crops(img, cfg.resolution, cfg.extra_crops and split == "train")):
            f = ddir / "img" / f"{r['sid']}_{c}.jpg"
            im.save(f, quality=93)
            out.append(dict(file=f.name, sid=r["sid"], crop=c, split=split, source=r["source"], title=r.get("title", ""),
                            licence=r.get("licence", ""), author=r.get("author", ""), page=r.get("page", ""),
                            description=r.get("description", ""), clip_rickshaw=r.get("clip_rickshaw", np.nan)))
    df = pd.DataFrame(out)
    df.attrs["stats"] = stats
    df.to_csv(meta_f, index=False)
    (ddir / "collect_stats.json").write_text(pd.Series(stats).to_json())
    if store is not None:
        with tarfile.open(tar_f, "w") as t:
            t.add(meta_f, "images.csv"); t.add(ddir / "img", "img"); t.add(ddir / "collect_stats.json", "collect_stats.json")
        store.put(tar_f, "data/images.tar")
    return df


def credits(df: pd.DataFrame) -> str:
    c = df.drop_duplicates("sid")
    c = c[c.source == "commons"]
    lines = ["# Training-image credits", "", "Freely licensed files from Wikimedia Commons used to train the LoRA "
             "(own / permitted photos are not listed).", "", "| file | author | licence |", "|---|---|---|"]
    for r in c.itertuples(index=False):
        lines.append(f"| [{r.title.replace('File:', '')}]({r.page}) | {str(r.author).replace('|', '/')} | {r.licence} |")
    return "\n".join(lines) + "\n"


def fingerprint(df) -> str:
    return hashlib.sha1("".join(sorted(df.file)).encode()).hexdigest()[:8]
