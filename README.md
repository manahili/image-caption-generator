# 🖼️ Image Caption Generator

**Fine-tuning BLIP (ViT + Transformer decoder) on COCO and Flickr8k, deployed as a public web app.**

[![Live Demo](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/manahili/Image_Caption_Generator)
[![Model](https://img.shields.io/badge/🤗%20Model-image--caption--blip-blue)](https://huggingface.co/manahili/image-caption-blip)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-BSD--3--Clause-green)

An artificial neural network project that turns any photograph into a natural-language caption. It combines a Vision Transformer image encoder with a Transformer text decoder, adapts it to new data without forgetting what it already knew, and serves it through a simple web interface.

👉 **Try it now:** https://huggingface.co/spaces/manahili/Image_Caption_Generator

---

## Table of contents

- [Features](#features)
- [How it works](#how-it-works)
- [Results](#results)
- [Quick start](#quick-start)
- [Training your own model](#training-your-own-model)
- [Project structure](#project-structure)
- [Key lessons](#key-lessons)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License and acknowledgements](#license-and-acknowledgements)

## Features

- Caption generation for arbitrary photos with beam search decoding
- Fine-tuning pipeline for **COCO + Flickr8k** (streamed, no 20 GB download)
- Anti-forgetting training recipe: frozen vision encoder, low learning rate, mixed datasets, best-checkpoint selection
- Automatic **before / after BLEU evaluation** against the pretrained baseline
- One-click notebook for Kaggle or Colab
- Public web app with a model selector (fine-tuned, BLIP Base, BLIP Large)

## How it works

```
Image (384x384)
   -> split into 16x16 patches (576 tokens) -> ViT-B/16 encoder (frozen)
   -> image embeddings
   -> Transformer text decoder (causal self-attention + cross-attention to the image)
   -> next-word probabilities -> beam search -> caption
```

| Component | Detail |
|---|---|
| Base model | `Salesforce/blip-image-captioning-base` (about 247M parameters) |
| Image encoder | ViT-B/16, frozen during fine-tuning |
| Text decoder | 12-layer BERT-style decoder with cross-attention, trainable |
| Loss | Token-level cross-entropy (teacher forcing) |
| Optimiser | AdamW, lr 1e-5, weight decay 0.01, cosine schedule with 5% warm-up |
| Stabilisation | fp16 mixed precision, gradient clipping at 1.0 |
| Data | ~15k COCO + ~6k Flickr8k images, 5 captions each (one sampled per epoch) |
| Model selection | Lowest validation loss |

## Results

BLEU on held-out images (150 per dataset), beam size 5. Replace the placeholders with the numbers printed by `train.py`.

| Model | COCO BLEU-1 | COCO BLEU-4 | Flickr8k BLEU-1 | Flickr8k BLEU-4 |
|---|---|---|---|---|
| Pretrained BLIP-base (baseline) | _fill_ | _fill_ | _fill_ | _fill_ |
| **Fine-tuned (this project)** | _fill_ | _fill_ | _fill_ | _fill_ |

> The evaluation sets are small, so differences of a few BLEU points are not statistically meaningful. See the report in `docs/` for details.

## Quick start

### Use the hosted app

No installation needed: https://huggingface.co/spaces/manahili/Image_Caption_Generator

### Run locally

```bash
git clone https://github.com/manahili/image-caption-generator.git
cd image-caption-generator
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/app_local.py
```

Open the printed local URL. If a `caption_model/` folder exists next to the script it is offered as a model; otherwise the pretrained BLIP models are used. A GPU is recommended but not required.

### Use the model in Python

```python
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

repo = "manahili/image-caption-blip"   # or "Salesforce/blip-image-captioning-base"
processor = BlipProcessor.from_pretrained(repo)
model = BlipForConditionalGeneration.from_pretrained(repo).eval()

image = Image.open("photo.jpg").convert("RGB")
inputs = processor(images=image, return_tensors="pt")
out = model.generate(**inputs, num_beams=5, max_length=30)
print(processor.decode(out[0], skip_special_tokens=True))
```

## Training your own model

1. Open `notebooks/image_caption_kaggle.ipynb` on **Kaggle** (GPU on, Internet on) or Google Colab.
2. Run the cells in order. Training takes roughly 1 to 2 hours on a T4/P100 GPU.
3. The best model is saved to `caption_model/` and BLEU scores are printed before and after training.
4. Download the zip or upload the folder to the Hugging Face Hub.

Settings live at the top of `src/train.py` (`N_COCO`, `N_FLICKR`, `EPOCHS`, `LR`, `BATCH_SIZE`, ...). If a COCO dataset name stops working on the Hub, edit the `COCO_DATASETS` list.

Never commit tokens. On Kaggle use **Add-ons, Secrets**.

## Project structure

```
image-caption-generator/
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── train.py                 # fine-tuning + BLEU evaluation
│   └── app_local.py             # local Gradio app
├── space/                       # files deployed to the Hugging Face Space
│   ├── app.py                   # ZeroGPU-ready app
│   ├── requirements.txt
│   └── README.md                # Space card with metadata
├── notebooks/
│   └── image_caption_kaggle.ipynb
└── docs/                        # proposal, report, documentation (PDF)
```

## Key lessons

1. **Catastrophic forgetting is real.** Fine-tuning on Flickr8k alone (mostly people, dogs and sports) made the model describe a butterfly photo as a man on a bicycle.
2. **The fix was a recipe, not one trick:** mix datasets, freeze the vision encoder, lower the learning rate, train fewer epochs, keep the best checkpoint.
3. **Always measure the baseline.** The script evaluates the pretrained model before training so improvement (or lack of it) is visible.

## Limitations

- One-sentence captions; fine details, text in images and rare objects can be missed.
- BLEU measures word overlap, not meaning; the evaluation sets are small.
- Training data biases can appear in captions.
- Not suitable for safety-critical use.

## Roadmap

- [ ] Separate held-out test split
- [ ] CIDEr, METEOR and SPICE metrics, plus human evaluation
- [ ] LoRA / adapter fine-tuning
- [ ] Larger COCO portion and image augmentation
- [ ] Urdu captions

## License and acknowledgements

Code: **BSD 3-Clause** (see `LICENSE`). Built on [Salesforce BLIP](https://github.com/salesforce/BLIP), Hugging Face Transformers and Datasets, PyTorch and Gradio. Data: COCO Captions and Flickr8k, used for research and educational purposes under their own terms.

**Author:** [Manaheel Hashim], [Islamia University Bahawalpur, Pakistan / Department Of Artificial Intelligence]
