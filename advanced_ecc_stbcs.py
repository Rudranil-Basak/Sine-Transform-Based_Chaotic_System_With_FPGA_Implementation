import numpy as np
import cv2
import hashlib
import matplotlib.pyplot as plt
from tinyec import registry
import secrets

# ==========================================
# 1. ECC KEY EXCHANGE & ENCRYPTION MODULE
# ==========================================
class ECCManager:
    def __init__(self, curve_name='secp256r1'):
        self.curve = registry.get_curve(curve_name)
        self.priv_key = secrets.randbelow(self.curve.field.n)
        self.pub_key = self.priv_key * self.curve.g

    def encrypt_secret(self, secret_float, receiver_pub_key):
        """Encrypts a float parameter (e.g., x0) using ECC Ephemeral Key Exchange."""
        ephem_priv = secrets.randbelow(self.curve.field.n)
        ephem_pub = ephem_priv * self.curve.g
        shared_point = ephem_priv * receiver_pub_key
        
        # Derive key mask from shared point X-coordinate
        key_mask = int(hashlib.sha256(str(shared_point.x).encode()).hexdigest(), 16)
        
        # Mask the floating point bits
        float_bits = int.from_bytes(np.float64(secret_float).tobytes(), 'big')
        cipher_bits = float_bits ^ (key_mask & 0xFFFFFFFFFFFFFFFF)
        
        return ephem_pub, cipher_bits

    def decrypt_secret(self, ephem_pub, cipher_bits):
        """Decrypts the float parameter using ECC Receiver Private Key."""
        shared_point = self.priv_key * ephem_pub
        key_mask = int(hashlib.sha256(str(shared_point.x).encode()).hexdigest(), 16)
        
        float_bits = cipher_bits ^ (key_mask & 0xFFFFFFFFFFFFFFFF)
        float_bytes = float_bits.to_bytes(8, 'big')
        return np.frombuffer(float_bytes, dtype=np.float64)[0]

# ==========================================
# 2. HASH-BASED DYNAMIC PARAMETER GENERATION
# ==========================================
def generate_hash_parameters(image):
    """Generates dynamic chaotic seeds x0 and r from SHA-256 hash of image."""
    img_bytes = image.tobytes()
    hash_hex = hashlib.sha256(img_bytes).hexdigest()
    
    # Split hash into chunks for floating point conversion in (0, 1)
    h1 = int(hash_hex[:16], 16)
    h2 = int(hash_hex[16:32], 16)
    
    x0 = (h1 % 10**8) / 10**8
    r = 0.5 + ((h2 % 10**8) / (2 * 10**8))  # Scale r into (0.5, 1.0)
    
    return x0, r, hash_hex

# ==========================================
# 3. ADAPTIVE SINE-LOGISTIC CHAOTIC MAP
# ==========================================
class AdaptiveSineLogistic:
    def __init__(self, x0, r):
        self.x = x0
        self.r = r

    def step(self):
        # Adaptive adjustment: parameter r adapts dynamically based on state x
        r_adaptive = self.r + 0.05 * np.sin(np.pi * self.x)
        r_adaptive = np.clip(r_adaptive, 0.01, 0.99)
        
        # Combined Sine-Logistic update
        logistic_part = 4 * r_adaptive * self.x * (1 - self.x)
        sine_part = (1 - r_adaptive) * np.sin(np.pi * self.x)
        
        self.x = np.sin(np.pi * (logistic_part + sine_part))
        return self.x

    def generate_multi_sequences(self, length):
        """Generates 3 multi-sequences for permutation and diffusion."""
        s1 = np.zeros(length, dtype=np.float64)
        s2 = np.zeros(length, dtype=np.float64)
        s3 = np.zeros(length, dtype=np.float64)
        
        for i in range(length):
            s1[i] = self.step()
            s2[i] = self.step()
            s3[i] = self.step()
            
        return s1, s2, s3

# ==========================================
# 4. MULTI-SEQUENCE PERMUTATION & DIFFUSION
# ==========================================
def encrypt_advanced(img, x0, r):
    h, w = img.shape
    total_pixels = h * w
    
    map_engine = AdaptiveSineLogistic(x0, r)
    s1, s2, s3 = map_engine.generate_multi_sequences(total_pixels)
    
    # Phase 1: Row/Column Multi-Sequence Permutation
    flat_img = img.flatten()
    sort_idx = np.argsort(s1)
    permuted_flat = flat_img[sort_idx]
    
    # Phase 2: Forward & Backward Multi-Sequence Diffusion
    # Uniformly distributed bytes using high-precision fractional digits mod 256
    key_bytes1 = (np.floor(np.abs(s2) * 1e14).astype(np.uint64) % 256).astype(np.uint8)
    key_bytes2 = (np.floor(np.abs(s3) * 1e14).astype(np.uint64) % 256).astype(np.uint8)
    
    # Forward diffusion
    diffused_forward = np.bitwise_xor(permuted_flat, key_bytes1)
    # Backward diffusion
    diffused_final = np.bitwise_xor(diffused_forward, key_bytes2)
    
    return diffused_final.reshape(h, w), sort_idx, key_bytes1, key_bytes2

def decrypt_advanced(enc_img, sort_idx, key_bytes1, key_bytes2):
    h, w = enc_img.shape
    flat_enc = enc_img.flatten()
    
    # Reverse Diffusion
    diffused_forward = np.bitwise_xor(flat_enc, key_bytes2)
    permuted_flat = np.bitwise_xor(diffused_forward, key_bytes1)
    
    # Reverse Permutation
    orig_flat = np.zeros_like(permuted_flat)
    orig_flat[sort_idx] = permuted_flat
    
    return orig_flat.reshape(h, w)

# ==========================================
# 5. EXECUTION & RESULTS PIPELINE
# ==========================================
if __name__ == "__main__":
    # Note: Requires `pip install tinyec opencv-python matplotlib`
    
    # Generate Synthetic Test Pattern
    orig_img = np.zeros((128, 128), dtype=np.uint8)
    orig_img[32:96, 32:96] = 255
    orig_img[48:80, 48:80] = 120

    # Step A: Hash-Based Seed Generation
    x0_hash, r_hash, img_sha = generate_hash_parameters(orig_img)
    print(f"[1] Image SHA-256 Hash    : {img_sha[:16]}...")
    print(f"[2] Hash-Derived x0 Seed : {x0_hash:.8f}")
    print(f"[3] Hash-Derived r Seed  : {r_hash:.8f}")

    # Step B: ECC Key Exchange Setup
    alice_ecc = ECCManager()  # Sender
    bob_ecc = ECCManager()    # Receiver
    
    # Encrypt dynamic secret x0 with Bob's ECC Public Key
    ephem_pub, enc_x0_bits = alice_ecc.encrypt_secret(x0_hash, bob_ecc.pub_key)
    dec_x0_hash = bob_ecc.decrypt_secret(ephem_pub, enc_x0_bits)
    print(f"[4] ECC Decrypted x0 Seed: {dec_x0_hash:.8f} (Match: {np.isclose(x0_hash, dec_x0_hash)})")

    # Step C: Advanced Multi-Sequence Encryption
    enc_img, sort_idx, k1, k2 = encrypt_advanced(orig_img, x0_hash, r_hash)
    dec_img = decrypt_advanced(enc_img, sort_idx, k1, k2)

    # Calculate Security Metrics
    hist, _ = np.histogram(enc_img, bins=256, range=(0, 256))
    prob = hist / hist.sum()
    entropy = -np.sum(prob[prob > 0] * np.log2(prob[prob > 0]))
    
    print(f"[5] Encrypted Image Information Entropy: {entropy:.6f} bits (Ideal: ~8.0)")

    # Plot Visual Outputs
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(orig_img, cmap='gray'); axes[0].set_title("Original Image")
    axes[1].imshow(enc_img, cmap='gray'); axes[1].set_title("Advanced Encrypted (ECC+SHA+Adaptive)")
    axes[2].imshow(dec_img, cmap='gray'); axes[2].set_title("Decrypted Image")
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.show()