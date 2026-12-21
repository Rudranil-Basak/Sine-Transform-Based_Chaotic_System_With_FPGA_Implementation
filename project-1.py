import numpy as np
import matplotlib.pyplot as plt

class STBCS:
    """
    Sine-Transform-Based Chaotic System (STBCS) Implementation
    Formulation: x_{i+1} = sin(pi * (f(a, x_i) + g(b, x_i)))
    Reference: IEEE TIE 2018 Paper by Hua et al.
    """
    def __init__(self, map_type='LS', r=0.5):
        self.map_type = map_type
        self.r = r

    def step(self, x, dtype=np.float64):
        x = dtype(x)
        r = dtype(self.r)
        pi = dtype(np.pi)

        if self.map_type == 'LS':
            # Logistic-Sine (LS) Map
            f_x = dtype(4) * r * x * (dtype(1) - x)
            g_x = (dtype(1) - r) * np.sin(pi * x)
            return np.sin(pi * (f_x + g_x))

        elif self.map_type == 'LT':
            # Logistic-Tent (LT) Map
            f_x = dtype(4) * r * x * (dtype(1) - x)
            g_x = (dtype(1) - r) * np.where(x < dtype(0.5), dtype(2) * x, dtype(2) * (dtype(1) - x))
            return np.sin(pi * (f_x + g_x))

        elif self.map_type == 'TS':
            # Tent-Sine (TS) Map
            f_x = r * np.where(x < dtype(0.5), dtype(2) * x, dtype(2) * (dtype(1) - x))
            g_x = (dtype(1) - r) * np.sin(pi * x)
            return np.sin(pi * (f_x + g_x))

        else:
            raise ValueError("Unsupported map type. Choose 'LS', 'LT', or 'TS'.")

    def generate_trajectory(self, x0=0.3, steps=100, dtype=np.float64):
        x = np.zeros(steps, dtype=dtype)
        x[0] = dtype(x0)
        for i in range(1, steps):
            x[i] = self.step(x[i-1], dtype=dtype)
        return x

def evaluate_accuracy(map_type='LS', r=0.5, x0=0.3, steps=100, eval_window=10):
    model = STBCS(map_type=map_type, r=r)
    
    # 1. Theoretical Reference Model (float64)
    ref_traj = model.generate_trajectory(x0=x0, steps=steps, dtype=np.float64)
    
    # 2. Hardware Simulation / Low-Precision Replica (float32)
    rep_traj = model.generate_trajectory(x0=x0, steps=steps, dtype=np.float32)

    # Absolute Error across full run
    abs_err = np.abs(ref_traj - rep_traj)

    # Compute Accuracy Metrics over initial convergence window
    mae = np.mean(abs_err[:eval_window])
    max_ae = np.max(abs_err[:eval_window])
    mse = np.mean((ref_traj[:eval_window] - rep_traj[:eval_window])**2)
    rmse = np.sqrt(mse)
    mape = np.mean(abs_err[:eval_window] / (np.abs(ref_traj[:eval_window]) + 1e-12)) * 100
    accuracy = 100.0 - mape
    
    signal_power = np.mean(ref_traj[:eval_window]**2)
    snr = 10 * np.log10(signal_power / (mse + 1e-12))

    # Print Formatted Results
    print(f"\n================ ACCURACY METRICS [{map_type} MAP] ================")
    print(f"MAE (Mean Absolute Error)     : {mae:.8e}")
    print(f"Max Absolute Error            : {max_ae:.8e}")
    print(f"MSE (Mean Squared Error)      : {mse:.8e}")
    print(f"RMSE (Root Mean Squared Error): {rmse:.8e}")
    print(f"MAPE (Percentage Error)       : {mape:.4f}%")
    print(f"Accuracy (%)                  : {accuracy:.4f}%")
    print(f"SNR (dB)                      : {snr:.8e}")

    # Plot Visual Comparisons
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.plot(ref_traj, 'b-o', markersize=3, label='Reference Model (float64)')
    ax1.plot(rep_traj, 'r--x', markersize=3, label='Hardware Replica (float32)')
    ax1.set_title(f"Trajectory Comparison: STBCS ({map_type} Map, r={r})")
    ax1.set_ylabel("State ($x_i$)")
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)

    ax2.plot(abs_err, 'g-', label='Absolute Error |Ref - Replica|')
    ax2.set_title("Precision Drift / Error Divergence Over Time")
    ax2.set_xlabel("Iteration ($i$)")
    ax2.set_ylabel("Absolute Error")
    ax2.set_yscale('log')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Evaluates the Logistic-Sine (LS) Map matching paper parameters (x0=0.3, r=0.5)
    evaluate_accuracy(map_type='LS', r=0.5, x0=0.3, steps=100)