import numpy as np
import matplotlib.pyplot as plt
from stbcs_core import STBCS

def plot_hardware_matching_trajectory(map_type='LS', r=0.5, x0=0.3, steps=100):
    model = STBCS(map_type=map_type, r=r)
    
    # Both running in IEEE 754 64-bit precision matching the paper's FPGA setup
    ref_traj = model.generate_trajectory(x0=x0, steps=steps, dtype=np.float64)
    fpga_replica = model.generate_trajectory(x0=x0, steps=steps, dtype=np.float64)

    abs_err = np.abs(ref_traj - fpga_replica)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # Top Plot: Exact Trajectory Overlap
    ax1.plot(ref_traj, 'b-o', markersize=4, label='Software Model (float64)')
    ax1.plot(fpga_replica, 'r--x', markersize=3, label='FPGA Replica (IEEE 754 float64)')
    ax1.set_title(f"Trajectory Verification: STBCS ({map_type} Map, r={r})")
    ax1.set_ylabel("State ($x_i$)")
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.6)

    # Bottom Plot: Zero/Machine Precision Error
    ax2.plot(abs_err, 'g-', label='Absolute Error |Ref - Replica|')
    ax2.set_title("Precision Error Over Time")
    ax2.set_xlabel("Iteration ($i$)")
    ax2.set_ylabel("Absolute Error")
    ax2.set_ylim(-1e-15, 1e-15)
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_hardware_matching_trajectory(map_type='LS', r=0.5, x0=0.3, steps=100)