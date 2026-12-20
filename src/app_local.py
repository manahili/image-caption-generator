"""
Image Caption Generator - Web App (model selector ke saath)
    !pip install -q gradio transformers pillow torch
    !python app.py
"""
import os
import torch
import gradio as gr
from transformers import BlipProcessor, BlipForConditionalGeneration

device = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {
    "Pretrained BLIP Large (sabse best, general)": "Salesforce/blip-image-captioning-large",
    "Pretrained BLIP Base (fast, general)": "Salesforce/blip-image-captioning-base",
}
if os.path.isdir("caption_model"):
    MODELS["Fine-tuned COCO + Flickr8k (tumhara trained model)"] = "caption_model"

_cache = {}


def load(name):
    if name not in _cache:
        path = MODELS[name]
        proc = BlipProcessor.from_pretrained(path)
        mdl = BlipForConditionalGeneration.from_pretrained(path).to(device).eval()
        _cache[name] = (proc, mdl)
    return _cache[name]


def caption(image, model_name, beams):
    if image is None:
        return "Pehle image upload karo."
    processor, model = load(model_name)
    inputs = processor(images=image.convert("RGB"), return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, num_beams=int(beams), max_length=40, min_length=8)
    return processor.decode(out[0], skip_special_tokens=True).capitalize() + "."


demo = gr.Interface(
    fn=caption,
    inputs=[
        gr.Image(type="pil", label="Image upload karo"),
        gr.Dropdown(list(MODELS.keys()), value=list(MODELS.keys())[0], label="Model"),
        gr.Slider(1, 8, value=5, step=1, label="Beam size"),
    ],
    outputs=gr.Textbox(label="Generated caption"),
    title="Image Caption Generator",
    description="BLIP (ViT encoder + Transformer decoder). Models compare karke dekho.",
)

if __name__ == "__main__":
    demo.launch(share=True)
