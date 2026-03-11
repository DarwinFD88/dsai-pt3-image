import gradio as gr
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor
import joblib
import os

processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
clf = joblib.load("model.pkl")   # your scikit-learn model

def classify_image(img: Image.Image):
    proc = processor(images=img, return_tensors="np")  # returns 'pixel_values' as numpy
    x = proc["pixel_values"][0]                        # shape: (3, 224, 224)
    x = x.flatten()                                    # shape: (150528,)
    pred = clf.predict([x])[0]
    return str(pred)

interface = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Image Classification (joblib pipeline)",
    description="Upload an image and classify it using a custom model trained on ViT-processed features."
)

interface.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
