# c:\dlgai\model.py
import tensorflow as tf
from tensorflow.keras import layers, Model

def build_autoencoder(input_shape=(256, 256, 3)):
    """Builds the convolutional autoencoder model."""
    
    # --- Encoder ---
    # The encoder's job is to compress the input image.
    inputs = layers.Input(shape=input_shape)
      
    # Conv Block 1: 256x256 -> 128x128
    x = layers.Conv2D(32, (3, 3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    
    # Conv Block 2: 128x128 -> 64x64
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    
    # Conv Block 3: 64x64 -> 32x32 (The "bottleneck")
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    encoded = layers.MaxPooling2D((2, 2), padding='same')(x)

    # --- Decoder ---
    # The decoder's job is to reconstruct the image from the compressed representation.
    
    # Deconv Block 1: 32x32 -> 64x64
    x = layers.Conv2DTranspose(128, (3, 3), strides=2, padding='same')(encoded)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    
    # Deconv Block 2: 64x64 -> 128x128
    x = layers.Conv2DTranspose(64, (3, 3), strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    
    # Deconv Block 3: 128x128 -> 256x256
    x = layers.Conv2DTranspose(32, (3, 3), strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    
    # Final layer to reconstruct the image.
    # It uses a 'sigmoid' activation to ensure output pixel values are between 0 and 1.
    decoded = layers.Conv2D(3, (3, 3), activation='sigmoid', padding='same')(x)
    
    # --- Autoencoder Model ---
    autoencoder = Model(inputs, decoded)
    return autoencoder
