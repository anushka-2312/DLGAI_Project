# c:\dlgai\main.py
import os
import tensorflow as tf

# Import our custom modules
from model import build_autoencoder
from utils import load_and_preprocess_image, add_noise, plot_results, calculate_metrics

# --- 1. Configuration ---
DATA_DIR = 'data'
IMG_SIZE = (128, 128) # Reduced from 256 to speed up training significantly
BATCH_SIZE = 32 # Increased batch size to process images faster
EPOCHS = 25 # Increased epochs for better quality
NOISE_FACTOR = 0.4

# --- 2. Build the Data Pipeline ---
print("Setting up data pipeline...")
# Get all image file paths
# Recursively find all image files in the data directory and its subdirectories
image_paths = []
for root, _, files in os.walk(DATA_DIR):
    for file in files:
        # Ignore hidden system files (like macOS ._ files) and check extension
        if file.lower().endswith(('.png', '.jpg', '.jpeg')) and not file.startswith('._'):
            full_path = os.path.join(root, file)
            # Ensure the file is not completely empty (0 bytes)
            if os.path.getsize(full_path) > 0:
                image_paths.append(full_path)
            
# Create a TensorFlow Dataset
dataset = tf.data.Dataset.from_tensor_slices(image_paths)

# Map the data loading and preprocessing functions
def prepare_data(path):
    clean_image = load_and_preprocess_image(path, img_size=IMG_SIZE)
    noisy_image = add_noise(clean_image, noise_factor=NOISE_FACTOR)
    # The model learns to map: noisy_image -> clean_image
    return noisy_image, clean_image

# Apply the preparation function, shuffle, batch, and prefetch
train_dataset = dataset.map(prepare_data, num_parallel_calls=tf.data.AUTOTUNE)
# Add ignore_errors() to automatically skip any corrupt or unreadable image files
train_dataset = train_dataset.ignore_errors()
train_dataset = train_dataset.shuffle(buffer_size=len(image_paths))
train_dataset = train_dataset.batch(BATCH_SIZE)
train_dataset = train_dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

print(f"Data pipeline created with {len(image_paths)} images.")

# --- 3. Build and Compile the Model ---
print("Building the autoencoder model...")
input_shape = IMG_SIZE + (3,)
autoencoder = build_autoencoder(input_shape)

# Compile the model. The goal is to minimize the difference (MSE)
# between the predicted image and the original clean image.
autoencoder.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), loss='mean_squared_error')
autoencoder.summary()
 
# --- 4. Train the Model ---
print(f"Starting training for {EPOCHS} epochs...")
history = autoencoder.fit(
    train_dataset,
    epochs=EPOCHS
)
print("Training complete.")

# --- 5. Save the Trained Model ---
autoencoder.save('resume_denoiser.keras')
print("Model saved as resume_denoiser.keras")

# --- 6. Evaluate and Visualize Results ---
print("Evaluating model and visualizing results...")
# Take one batch from the dataset to test on
test_batch = train_dataset.take(1)
for noisy_images, clean_images in test_batch:
    denoised_images = autoencoder.predict(noisy_images)
 
    # Display results for the first 3 images in the batch
    for i in range(min(3, BATCH_SIZE)):
        original = clean_images[i]
        noisy = noisy_images[i]
        denoised = denoised_images[i]
        
        # Calculate and print metrics
        mse, psnr, ssim = calculate_metrics(original, denoised)
        print(f"\n--- Image {i+1} Metrics ---")
        print(f"MSE: {mse:.4f}")
        print(f"PSNR: {psnr:.2f} dB")
        print(f"SSIM: {ssim:.4f}")
        
        # Plot the images
        plot_results(original, noisy, denoised)
