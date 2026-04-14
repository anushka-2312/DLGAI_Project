import os
import io
import base64
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template
from PIL import Image
from utils import add_noise

# Tell Flask to look for templates in the current directory instead of a 'templates' folder
app = Flask(__name__, template_folder='.')
 
# Load the trained model saved by main.py
MODEL_PATH = 'resume_denoiser.keras'
model = None
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)

def get_base64_image(image_array):
    """Converts a numpy array (0-1 range) to a base64 string for HTML display."""
    # Use np.clip to prevent any glitchy pixels or out-of-bounds rendering
    image_clipped = np.clip(image_array, 0.0, 1.0)
    image_uint8 = (image_clipped * 255).astype(np.uint8)
    img = Image.fromarray(image_uint8)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', error='No file uploaded.')
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', error='No file selected.')
            
        if file and model:
            # Read and preprocess the uploaded image
            img = Image.open(file.stream).convert('RGB')
            img = img.resize((128, 128)) # Must match IMG_SIZE from main.py
            img_array = np.array(img) / 255.0
            
            # Add noise using the function from your utils.py
            noisy_tensor = add_noise(tf.convert_to_tensor(img_array, dtype=tf.float32))
            noisy_array = noisy_tensor.numpy()
            
            # Denoise the image using the loaded model
            input_batch = np.expand_dims(noisy_array, axis=0)
            denoised_batch = model.predict(input_batch)
            denoised_array = denoised_batch[0]
            
            # Convert the arrays to base64 images so HTML can render them directly
            original_b64 = get_base64_image(img_array)
            noisy_b64 = get_base64_image(noisy_array)
            denoised_b64 = get_base64_image(denoised_array)
            
            return render_template('index.html', 
                                   original=original_b64, 
                                   noisy=noisy_b64, 
                                   denoised=denoised_b64)
        elif not model:
            return render_template('index.html', error='Model not found. Run main.py to train it first!')
            
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)