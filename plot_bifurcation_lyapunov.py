import numpy as np
import matplotlib.pyplot as plt
from stbcs_core import STBCS

def lyapunov_exponent(map_type='LS', r=0.5, x0=0.3, steps=1000):
    """Calculates Largest Lyapunov Exponent (LLE) using analytical derivatives."""
    x = x0
    le_sum = 0.0
    
    # Discard initial transient iterations
    for _ in range(100):
        model = STBCS(map_type=map_type, r=r)
        x = model.step(x)
        
    for _ in range(steps):
        # Numerical derivative approximation f'(x)
        dx = 1e-7
        model = STBCS(map_type=map_type, r=r)
        x_next = model.step(x)
        x_next_dx = model.step(x + dx)
        df = abs((x_next_dx - x_next) / dx)
        
        if df > 0:
            le_sum += np.log(df)
        x = x_next
        
    return le_sum / steps

def generate_bifurcation_and_lyapunov():
    r_values = np.linspace(0.01, 0.99, 300)
    map_types = ['LS', 'LT', 'TS']
    
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    
    for idx, m_type in enumerate(map_types):
        le_list = []
        
        # 1. Bifurcation Diagram Data Generation
        for r in r_values:
            model = STBCS(map_type=m_type, r=r)
            # Generate long trajectory and discard transient steps
            traj = model.generate_trajectory(x0=0.3, steps=400, dtype=np.float64)[100:]
            
            # Plot last 300 states for each r (Bifurcation)
            axes[idx, 0].plot([r] * len(traj), traj, 'k,', alpha=0.15)
            
            # Calculate Lyapunov Exponent
            le_val = lyapunov_exponent(map_type=m_type, r=r, x0=0.3, steps=300)
            le_list.append(le_val)
            
        # Left Column: Bifurcation Diagrams
        axes[idx, 0].set_title(f'Bifurcation Diagram: {m_type} Map')
        axes[idx, 0].set_ylabel('$x_i$')
        axes[idx, 0].set_xlabel('$r$')
        axes[idx, 0].set_ylim(0, 1)
        axes[idx, 0].grid(True, linestyle='--', alpha=0.4)
        
        # Right Column: Lyapunov Exponents (LLE)
        axes[idx, 1].plot(r_values, le_list, 'r-', linewidth=1.2, label=f'LLE of {m_type} Map')
        axes[idx, 1].axhline(0, color='black', linestyle=':', linewidth=1)
        axes[idx, 1].set_title(f'Lyapunov Exponent ($\lambda$): {m_type} Map')
        axes[idx, 1].set_ylabel('$\lambda$')
        axes[idx, 1].set_xlabel('$r$')
        axes[idx, 1].grid(True, linestyle='--', alpha=0.4)
        axes[idx, 1].legend()

    plt.suptitle("STBCS Bifurcation Diagrams & Lyapunov Exponents", fontsize=14)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    generate_bifurcation_and_lyapunov()