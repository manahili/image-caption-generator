"""
Image Caption Generator - Training (COCO + Flickr8k dono)
Pretrained BLIP ko dono datasets par fine-tune karta hai, bina purana gyaan bhoole.

Google Colab (T4 GPU on karo):
    !pip install -q transformers datasets accelerate pillow nltk
    !python train.py
Output: "caption_model/" folder (app.py automatically use karega)
"""
import io
import random
import torch
from PIL import Image
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import BlipProcessor, BlipForConditionalGeneration, get_cosine_schedule_with_warmup
from nltk.translate.bleu_score import corpus_bleu

# ---------------- Config ----------------
BASE_MODEL = "Salesforce/blip-image-captioning-base"
FLICKR_DATASETS = ["jxie/flickr8k"]
# COCO ka koi ek dataset chal jayega; pehla jo load ho jaye wahi use hoga.
# Agar sab fail ho, Hugging Face par "coco captions" search karke yahan naam daal do.
COCO_DATASETS = ["jxie/coco_captions", "lmms-lab/COCO-Caption", "Multimodal-Fatima/COCO_captions_train"]
N_FLICKR = 6000      # Flickr8k ki saari train images
N_COCO = 15000       # COCO ka hissa (zyada = better, par slow)
N_VAL = 150          # har dataset se validation images
EPOCHS = 2
BATCH_SIZE = 8
LR = 1e-5            # chhota LR = purana gyaan nahi bhoolta
MAX_LEN = 40
SAVE_DIR = "caption_model"
SEED = 42
# ----------------------------------------

random.seed(SEED)
torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"
print("Device:", device)
if device == "cpu":
    print("WARNING: GPU nahi hai. Colab me Runtime > Change runtime type > T4 GPU karo.")


def extract_captions(ex):
    """Alag-alag datasets ke caption formats ko ek list me badalta hai."""
    caps = [v for k, v in ex.items() if k.startswith("caption_") and isinstance(v, str)]
    if caps:
        return caps
    for k in ("sentences_raw", "captions", "answer", "caption", "sentences", "text"):
        v = ex.get(k)
        if isinstance(v, str):
            return [v]
        if isinstance(v, list):
            out = []
            for s in v:
                if isinstance(s, str):
                    out.append(s)
                elif isinstance(s, dict) and isinstance(s.get("raw"), str):
                    out.append(s["raw"])
            if out:
                return out
    return []


def to_jpeg_bytes(img):
    img = img.convert("RGB")
    img.thumbnail((384, 384))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def collect(names, n, source):
    """Streaming se sirf n examples leta hai (poora 20GB download nahi hota)."""
    for name in names:
        for split in ("train", "validation", "val", "test"):
            try:
                stream = iter(load_dataset(name, split=split, streaming=True))
                first = next(stream)
                if "image" not in first or not extract_captions(first):
                    raise ValueError("image/caption column nahi mila")
                items, ex = [], first
                while True:
                    caps = extract_captions(ex)
                    if caps:
                        items.append({"img": to_jpeg_bytes(ex["image"]), "caps": caps, "src": source})
                    if len(items) >= n:
                        break
                    try:
                        ex = next(stream)
                    except StopIteration:
                        break
                print(f"[{source}] {name} ({split}): {len(items)} images loaded")
                return items
            except Exception as e:
                print(f"[{source}] skip {name}/{split}: {str(e)[:80]}")
    raise RuntimeError(f"{source}: koi dataset load nahi hua. COCO_DATASETS/FLICKR_DATASETS list check karo.")


flickr = collect(FLICKR_DATASETS, N_FLICKR, "flickr")
coco = collect(COCO_DATASETS, N_COCO + N_VAL, "coco")
random.shuffle(flickr)
random.shuffle(coco)
val_flickr, train_flickr = flickr[:N_VAL], flickr[N_VAL:]
val_coco, train_coco = coco[:N_VAL], coco[N_VAL:]
train_items = train_flickr + train_coco
val_items = val_flickr + val_coco
print(f"Train: {len(train_items)} | Val: {len(val_items)}")

processor = BlipProcessor.from_pretrained(BASE_MODEL)
model = BlipForConditionalGeneration.from_pretrained(BASE_MODEL).to(device)


def collate(batch):
    images = [Image.open(io.BytesIO(b["img"])).convert("RGB") for b in batch]
    texts = [random.choice(b["caps"]).strip().lower() for b in batch]
    enc = processor(images=images, text=texts, padding=True, truncation=True,
                    max_length=MAX_LEN, return_tensors="pt")
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100
    enc["labels"] = labels
    return enc


def bleu_on(m, items, tag):
    m.eval()
    refs, hyps = [], []
    for it in items:
        img = Image.open(io.BytesIO(it["img"])).convert("RGB")
        inputs = processor(images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            out = m.generate(**inputs, num_beams=5, max_length=30)
        hyps.append(processor.decode(out[0], skip_special_tokens=True).lower().split())
        refs.append([c.lower().split() for c in it["caps"]])
    b1 = corpus_bleu(refs, hyps, weights=(1, 0, 0, 0))
    b4 = corpus_bleu(refs, hyps, weights=(0.25, 0.25, 0.25, 0.25))
    print(f"  {tag}: BLEU-1 {b1:.3f} | BLEU-4 {b4:.3f}")


print("\nTraining se PEHLE (pretrained baseline):")
bleu_on(model, val_coco, "COCO val")
bleu_on(model, val_flickr, "Flickr val")

# Vision encoder freeze: purani visual understanding safe rehti hai
for p in model.vision_model.parameters():
    p.requires_grad = False

train_dl = DataLoader(train_items, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate, num_workers=2)
val_dl = DataLoader(val_items, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate, num_workers=2)

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
total_steps = EPOCHS * len(train_dl)
scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)


def to_dev(b):
    return {k: v.to(device) for k, v in b.items()}


@torch.no_grad()
def val_loss():
    model.eval()
    tot, n = 0.0, 0
    for b in val_dl:
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            tot += model(**to_dev(b)).loss.item()
        n += 1
    return tot / n


best = float("inf")
for epoch in range(1, EPOCHS + 1):
    model.train()
    running = 0.0
    for step, b in enumerate(train_dl, 1):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            loss = model(**to_dev(b)).loss
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running += loss.item()
        if step % 100 == 0:
            print(f"Epoch {epoch} | step {step}/{len(train_dl)} | train loss {running / step:.4f}")
    vl = val_loss()
    print(f"==> Epoch {epoch} | val loss {vl:.4f}")
    if vl < best:
        best = vl
        model.save_pretrained(SAVE_DIR)
        processor.save_pretrained(SAVE_DIR)
        print("Best model saved ->", SAVE_DIR)

print("\nTraining ke BAAD (fine-tuned):")
model = BlipForConditionalGeneration.from_pretrained(SAVE_DIR).to(device)
bleu_on(model, val_coco, "COCO val")
bleu_on(model, val_flickr, "Flickr val")
print("Done. Ab app.py chalao.")
