# c:\dlgai\utils.py
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def load_and_preprocess_image(path, img_size=(256, 256)):
    """Loads, decodes, resizes, and normalizes an image file."""
    # Read the file from the path
    image = tf.io.read_file(path)
    # Decode the image file into a tensor (3 channels for JPEG/PNG)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    # Resize to a fixed size
    image = tf.image.resize(image, img_size)
    # Normalize pixel values to the [0, 1] range
    image = image / 255.0
    return image

def add_noise(image, noise_factor=0.4):
    """Adds Gaussian noise to an image tensor."""
    noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=1.0) * noise_factor
    noisy_image = image + noise
    # Clip the values to ensure they remain in the [0, 1] range
    noisy_image = tf.clip_by_value(noisy_image, 0.0, 1.0)
    return noisy_image

def calculate_metrics(original, denoised):
    """Calculates MSE, PSNR, and SSIM between two images."""
    # Ensure images are in numpy format and correct data type for skimage
    original_np = np.asarray(original)
    denoised_np = np.asarray(denoised)

    # MSE is calculated by TensorFlow, but we can do it here for consistency
    mse = np.mean((original_np - denoised_np) ** 2)
    
    # PSNR
    psnr = peak_signal_noise_ratio(original_np, denoised_np, data_range=1.0)
    
    # SSIM
    ssim = structural_similarity(original_np, denoised_np, data_range=1.0, channel_axis=-1, win_size=7)
    
    return mse, psnr, ssim

def plot_results(original, noisy, denoised):
    """Displays the original, noisy, and denoised images."""
    plt.figure(figsize=(15, 5))
    
    # Original Image
    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.imshow(original)
    plt.axis('off')
    
    # Noisy Image
    plt.subplot(1, 3, 2)
    plt.title("Noisy Input")
    plt.imshow(noisy)
    plt.axis('off')
    
    # Denoised Image
    plt.subplot(1, 3, 3)
    plt.title("Denoised Output")
    plt.imshow(denoised)
    plt.axis('off')
     
    plt.show()
