---
title: Image Caption Generator
emoji: 🖼️
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: bsd-3-clause
short_description: Caption any image with a fine-tuned BLIP model
---

# 🖼️ Image Caption Generator

Upload any photo and get a natural-language caption in seconds. The app is built on **BLIP** (a Vision Transformer encoder with a Transformer text decoder) that was fine-tuned on a mixture of the **COCO Captions** and **Flickr8k** datasets.

## How to use

1. Upload an image (or drag and drop it).
2. Choose a model from the dropdown.
3. Adjust the beam size if you like (higher = slightly better captions, slower).
4. Click **Submit** and read the caption.

The first request can take a minute while the model loads. If the Space has been idle it may need a short time to wake up.

## Available models

| Model | Description |
|---|---|
| **Fine-tuned model** | BLIP-base fine-tuned on COCO + Flickr8k (appears when the model repo is available) |
| **Pretrained BLIP Base** | Salesforce BLIP captioning checkpoint, fast |
| **Pretrained BLIP Large** | Larger Salesforce checkpoint, usually the most detailed captions |

## Model and training summary

- **Architecture:** ViT-B/16 image encoder + BERT-style text decoder with cross-attention (BLIP).
- **Data:** about 15,000 COCO images and about 6,000 Flickr8k images, five human captions per image.
- **Training recipe:** vision encoder frozen, AdamW (learning rate 1e-5, weight decay 0.01), cosine schedule with warm-up, mixed precision (fp16), gradient clipping (1.0), 2 epochs, best checkpoint chosen by validation loss.
- **Why this recipe:** an earlier run fine-tuned on Flickr8k only and forgot general knowledge (catastrophic forgetting). Mixing datasets, freezing the encoder and using a low learning rate fixed this.
- **Evaluation:** BLEU-1 and BLEU-4 on held-out images (see the project report for the full table).

## Limitations

- Captions are one sentence and can miss fine details, text in images or unusual objects.
- The models can reflect biases present in their training data.
- Do not rely on the captions for safety-critical decisions.
- Runs on shared ZeroGPU hardware, so daily GPU quota limits may apply.

## Privacy

The application code does not store uploaded images. Please do not upload sensitive or private photos to a public demo.

## Intended use and license

For research and educational use. Code is released under the **BSD 3-Clause** license. Based on Salesforce BLIP; trained on COCO Captions and Flickr8k, which have their own terms of use.

## Links

- 💻 Source code: https://github.com/YOUR_GITHUB_USERNAME/image-caption-generator
- 🤗 Model: https://huggingface.co/manahili/image-caption-blip

## Acknowledgements

Salesforce Research for BLIP, the COCO and Flickr8k dataset authors, Hugging Face (Transformers, Datasets, Spaces) and Gradio.
