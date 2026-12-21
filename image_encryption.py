import numpy as np
import matplotlib.pyplot as plt

class STBCS:
    def __init__(self, map_type='LS', r=0.5):
        self.map_type = map_type
        self.r = r

    def step(self, x):
        r = self.r
        pi = np.pi
        if self.map_type == 'LS':
            f_x = 4 * r * x * (1 - x)
            g_x = (1 - r) * np.sin(pi * x)
            return np.sin(pi * (f_x + g_x))
        elif self.map_type == 'LT':
            f_x = 4 * r * x * (1 - x)
            g_x = (1 - r) * np.where(x < 0.5, 2 * x, 2 * (1 - x))
            return np.sin(pi * (f_x + g_x))
        elif self.map_type == 'TS':
            f_x = r * np.where(x < 0.5, 2 * x, 2 * (1 - x))
            g_x = (1 - r) * np.sin(pi * x)
            return np.sin(pi * (f_x + g_x))

    def generate_sequence(self, x0, length):
        x = np.zeros(length, dtype=np.float64)
        x[0] = x0
        for i in range(1, length):
            x[i] = self.step(x[i-1])
        return x

def encrypt_image(img, x0=0.3, r=0.5, map_type='LS'):
    h, w = img.shape
    total_pixels = h * w
    
    # Generate Chaotic Key Stream
    stbcs = STBCS(map_type=map_type, r=r)
    key_seq = stbcs.generate_sequence(x0=x0, length=total_pixels + 100)[100:]
    
    # 1. Permutation (Pixel Position Shuffling)
    sort_indices = np.argsort(key_seq)
    flat_img = img.flatten()
    permuted_img = flat_img[sort_indices]
    
    # 2. Diffusion (Bitwise XOR with key stream)
    key_bytes = (key_seq * 255).astype(np.uint8)
    encrypted_flat = np.bitwise_xor(permuted_img, key_bytes)
    
    return encrypted_flat.reshape(h, w), sort_indices, key_bytes

def decrypt_image(enc_img, sort_indices, key_bytes):
    h, w = enc_img.shape
    flat_enc = enc_img.flatten()
    
    # Reverse Diffusion
    permuted_flat = np.bitwise_xor(flat_enc, key_bytes)
    
    # Reverse Permutation
    orig_flat = np.zeros_like(permuted_flat)
    orig_flat[sort_indices] = permuted_flat
    return orig_flat.reshape(h, w)

if __name__ == "__main__":
    # Create a test pattern image (128x128)
    img = np.zeros((128, 128), dtype=np.uint8)
    img[32:96, 32:96] = 255  # White square on black background

    # Encrypt
    enc_img, sort_idx, key_bytes = encrypt_image(img, x0=0.3, r=0.5, map_type='LS')
    
    # Decrypt
    dec_img = decrypt_image(enc_img, sort_idx, key_bytes)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img, cmap='gray'); axes[0].set_title("Original Image")
    axes[1].imshow(enc_img, cmap='gray'); axes[1].set_title("Encrypted Image (STBCS)")
    axes[2].imshow(dec_img, cmap='gray'); axes[2].set_title("Decrypted Image")
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.show()