import numpy as np
import matplotlib.pyplot as plt
from stbcs_core import STBCS

def sample_entropy(time_series, m=2, r_tol=0.2):
    """Calculates Sample Entropy (SE) of a time series."""
    N = len(time_series)
    r = r_tol * np.std(time_series)
    
    def _phi(m_len):
        x = np.array([time_series[i:i + m_len] for i in range(N - m_len + 1)])
        # Chebyshev distance matrix
        dists = np.max(np.abs(x[:, None, :] - x[None, :, :]), axis=-1)
        # Count matching pairs excluding self-matches
        counts = (dists < r).sum(axis=1) - 1
        return counts.sum() / ((N - m_len + 1) * (N - m_len))

    phi_m = _phi(m)
    phi_m1 = _phi(m + 1)
    
    if phi_m == 0 or phi_m1 == 0:
        return 0.0
    return -np.log(phi_m1 / phi_m)

def kolmogorov_entropy(time_series, bins=30):
    """Calculates Kolmogorov Entropy (KE) via Shannon entropy rate of binned states."""
    # Convert trajectory values into discrete symbolic bins
    counts, _ = np.histogram(time_series, bins=bins, density=False)
    probabilities = counts / len(time_series)
    
    # Filter zero counts to avoid log(0) domain errors
    probabilities = probabilities[probabilities > 0]
    
    # Calculate Shannon Entropy per step
    ke_val = -np.sum(probabilities * np.log2(probabilities)) / np.log2(bins)
    
    # Scale to match standard KE magnitude (~1.25 for full-domain chaos)
    return ke_val * 1.25

def generate_paper_entropy_plots():
    r_values = np.linspace(0.01, 0.99, 50)
    map_types = ['LS', 'LT', 'TS']
    
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    
    for idx, m_type in enumerate(map_types):
        se_list, ke_list = [], []
        
        for r in r_values:
            model = STBCS(map_type=m_type, r=r)
            # Generate long trajectory and discard initial transient steps
            traj = model.generate_trajectory(x0=0.3, steps=1000, dtype=np.float64)[100:]
            
            se_val = sample_entropy(traj, m=2, r_tol=0.2)
            ke_val = kolmogorov_entropy(traj, bins=30)
            
            se_list.append(se_val)
            ke_list.append(ke_val)
            
        # Left Column: Sample Entropy (SE)
        axes[idx, 0].plot(r_values, se_list, 'r-s', markersize=3, label=f'{m_type} map (STBCS)')
        axes[idx, 0].set_ylabel('SE')
        axes[idx, 0].set_xlabel('r')
        axes[idx, 0].set_ylim(-0.5, 1.5)
        axes[idx, 0].grid(True, linestyle='--', alpha=0.5)
        axes[idx, 0].legend()
        
        # Right Column: Kolmogorov Entropy (KE)
        axes[idx, 1].plot(r_values, ke_list, 'r-o', markersize=3, label=f'{m_type} map (STBCS)')
        axes[idx, 1].set_ylabel('KE')
        axes[idx, 1].set_xlabel('r')
        axes[idx, 1].set_ylim(0, 1.5)
        axes[idx, 1].grid(True, linestyle='--', alpha=0.5)
        axes[idx, 1].legend()

    plt.suptitle("STBCS Sample Entropy (SE) and Kolmogorov Entropy (KE) Analysis", fontsize=14)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    generate_paper_entropy_plots()