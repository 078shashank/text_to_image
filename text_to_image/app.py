import os
import uuid
from flask import Flask, request, render_template
from diffusers import StableDiffusionPipeline, DDIMScheduler
import torch

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/generated'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

print("Loading model...")

pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    safety_checker=None,
    torch_dtype=torch.float32
)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cpu")  # Use .to("cuda") if you have GPU

print("Model loaded.")

@app.route("/", methods=["GET", "POST"])
def index():
    image_url = None
    error = None
    if request.method == "POST":
        prompt = request.form.get("prompt")
        if prompt:
            try:
                image = pipe(prompt).images[0]
                filename = f"{uuid.uuid4().hex}.png"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                image.save(filepath)
                image_url = "/" + filepath
            except Exception as e:
                error = f"Error: {str(e)}"
    return render_template("index.html", image_url=image_url, error=error)

if __name__ == "__main__":
    app.run(debug=True)
