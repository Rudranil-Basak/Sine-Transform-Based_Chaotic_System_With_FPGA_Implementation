import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

# --- 1. STBCS Chaotic Generator ---
class STBCS:
    def __init__(self, map_type='LS', r=0.5):
        self.map_type = map_type
        self.r = r

    def step(self, x):
        r, pi = self.r, np.pi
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

# --- 2. Encryption & Decryption Pipeline ---
def encrypt_image(img, x0=0.3, r=0.5, map_type='LS'):
    h, w = img.shape
    total_pixels = h * w
    
    stbcs = STBCS(map_type=map_type, r=r)
    key_seq = stbcs.generate_sequence(x0=x0, length=total_pixels + 100)[100:]
    
    # Permutation (Shuffling)
    sort_indices = np.argsort(key_seq)
    flat_img = img.flatten()
    permuted_img = flat_img[sort_indices]
    
    # Diffusion (XOR Operation)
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

# --- 3. Security Metrics ---
def calculate_entropy(img):
    hist, _ = np.histogram(img, bins=256, range=(0, 256))
    prob = hist / hist.sum()
    prob = prob[prob > 0]
    return -np.sum(prob * np.log2(prob))

def calculate_correlation(img, num_samples=2000):
    h, w = img.shape
    x_coords = np.random.randint(0, h - 1, num_samples)
    y_coords = np.random.randint(0, w - 1, num_samples)
    
    # Horizontal adjacent pixels
    x_pixels = img[x_coords, y_coords]
    y_pixels = img[x_coords, y_coords + 1]
    
    corr, _ = pearsonr(x_pixels, y_pixels)
    return corr

# --- 4. Main Execution & Visualizations ---
if __name__ == "__main__":
    # Create test image (128x128 grid pattern)
    np.random.seed(42)
    orig_img = np.zeros((128, 128), dtype=np.uint8)
    orig_img[32:96, 32:96] = 255
    orig_img[48:80, 48:80] = 100

    # Execute Encryption & Decryption
    enc_img, sort_idx, key_bytes = encrypt_image(orig_img, x0=0.3, r=0.5, map_type='LS')
    dec_img = decrypt_image(enc_img, sort_idx, key_bytes)

    # Compute Security Metrics
    orig_entropy = calculate_entropy(orig_img)
    enc_entropy = calculate_entropy(enc_img)
    orig_corr = calculate_correlation(orig_img)
    enc_corr = calculate_correlation(enc_img)

    print("\n================ SECURITY ANALYSIS RESULTS ================")
    print(f"Original Image Shannon Entropy  : {orig_entropy:.6f} bits")
    print(f"Encrypted Image Shannon Entropy : {enc_entropy:.6f} bits (Ideal: ~8.0)")
    print(f"Original Pixel Correlation     : {orig_corr:.6f}")
    print(f"Encrypted Pixel Correlation    : {enc_corr:.6f} (Ideal: ~0.0)")

    # Plot Visual Outputs and Histograms
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    
    axes[0, 0].imshow(orig_img, cmap='gray')
    axes[0, 0].set_title("Original Image")
    
    axes[0, 1].imshow(enc_img, cmap='gray')
    axes[0, 1].set_title("Encrypted Image (STBCS)")
    
    axes[0, 2].imshow(dec_img, cmap='gray')
    axes[0, 2].set_title("Decrypted Image")
    
    # Histograms
    axes[1, 0].hist(orig_img.ravel(), bins=256, color='black', alpha=0.7)
    axes[1, 0].set_title("Original Histogram")
    
    axes[1, 1].hist(enc_img.ravel(), bins=256, color='red', alpha=0.7)
    axes[1, 1].set_title("Encrypted Histogram (Flat)")
    
    axes[1, 2].hist(dec_img.ravel(), bins=256, color='black', alpha=0.7)
    axes[1, 2].set_title("Decrypted Histogram")
    
    for ax in axes[0]: ax.axis('off')
    plt.tight_layout()
    plt.show()