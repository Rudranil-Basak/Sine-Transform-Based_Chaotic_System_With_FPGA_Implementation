import numpy as np
from advanced_ecc_stbcs import encrypt_advanced, generate_hash_parameters

def calculate_npcr_uaci(img1, img2):
    """Calculates NPCR (Number of Pixels Change Rate) and UACI (Unified Average Changing Intensity)."""
    diff = img1 != img2
    npcr = (np.sum(diff) / img1.size) * 100
    uaci = (np.sum(np.abs(img1.astype(np.int16) - img2.astype(np.int16))) / (img1.size * 255)) * 100
    return npcr, uaci

if __name__ == "__main__":
    # Standard Test Image
    img = np.zeros((128, 128), dtype=np.uint8)
    img[32:96, 32:96] = 255
    
    # 1. Base Encryption
    x0, r, _ = generate_hash_parameters(img)
    c1, _, _, _ = encrypt_advanced(img, x0, r)
    
    # 2. Modified Image (1 Pixel Shift for Plaintext Sensitivity Test)
    img_mod = img.copy()
    img_mod[0, 0] = 1 if img[0, 0] == 0 else 0
    x0_mod, r_mod, _ = generate_hash_parameters(img_mod)
    c2, _, _, _ = encrypt_advanced(img_mod, x0_mod, r_mod)
    
    # 3. Key Sensitivity Test (Slight perturbation in initial seed: x0 + 1e-15)
    c3, _, _, _ = encrypt_advanced(img, x0 + 1e-15, r)
    
    # Compute NPCR and UACI
    npcr_p, uaci_p = calculate_npcr_uaci(c1, c2)
    npcr_k, uaci_k = calculate_npcr_uaci(c1, c3)
    
    print("======== DIFFERENTIAL & KEY SENSITIVITY RESULTS ========")
    print(f"Plaintext Sensitivity (1-pixel change):")
    print(f"  - NPCR: {npcr_p:.4f}% (Ideal: ~99.61%)")
    print(f"  - UACI: {uaci_p:.4f}% (Ideal: ~33.46%)")
    print(f"\nKey Sensitivity (x0 + 10^-15 change):")
    print(f"  - NPCR: {npcr_k:.4f}% (Ideal: ~99.61%)")
    print(f"  - UACI: {uaci_k:.4f}% (Ideal: ~33.46%)")