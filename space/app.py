"""Image Caption Generator - Hugging Face Space (ZeroGPU ke liye)."""
import spaces  # IMPORTANT: sabse pehle import hona chahiye (torch se pehle)
import torch
import gradio as gr
from huggingface_hub import HfApi
from transformers import BlipProcessor, BlipForConditionalGeneration

MY_MODEL = "manahili/image-caption-blip"

MODELS = {}
try:  # fine-tuned model sirf tab dikhao jab woh Hugging Face par maujood ho
    HfApi().model_info(MY_MODEL)
    MODELS["Mera Fine-tuned model (COCO + Flickr8k)"] = MY_MODEL
except Exception:
    print("Fine-tuned model abhi upload nahi hua, sirf pretrained models dikhenge.")
MODELS["Pretrained BLIP Base (fast)"] = "Salesforce/blip-image-captioning-base"
MODELS["Pretrained BLIP Large (best)"] = "Salesforce/blip-image-captioning-large"

_cache = {}


def load(name):
    """Model CPU par load hota hai; GPU par bhejna caption() ke andar hota hai."""
    if name not in _cache:
        _cache.clear()
        path = MODELS[name]
        _cache[name] = (
            BlipProcessor.from_pretrained(path),
            BlipForConditionalGeneration.from_pretrained(path).eval(),
        )
    return _cache[name]


@spaces.GPU(duration=60)
def caption(image, model_name, beams):
    if image is None:
        return "Pehle image upload karo."
    processor, model = load(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    inputs = processor(images=image.convert("RGB"), return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, num_beams=int(beams), max_length=40, min_length=8)
    model.to("cpu")
    return processor.decode(out[0], skip_special_tokens=True).capitalize() + "."


demo = gr.Interface(
    fn=caption,
    inputs=[
        gr.Image(type="pil", label="Image upload karo"),
        gr.Dropdown(list(MODELS.keys()), value=list(MODELS.keys())[0], label="Model"),
        gr.Slider(1, 6, value=3, step=1, label="Beam size"),
    ],
    outputs=gr.Textbox(label="Generated caption"),
    title="Image Caption Generator",
    description="BLIP (ViT encoder + Transformer decoder), COCO + Flickr8k par fine-tuned. "
                "Research/educational use. Based on Salesforce BLIP.",
)

demo.launch()
