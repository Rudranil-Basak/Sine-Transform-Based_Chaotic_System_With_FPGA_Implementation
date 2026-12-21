import numpy as np

class STBCS:
    """
    Sine-Transform-Based Chaotic System (STBCS) Framework
    Formulation: x_{i+1} = sin(pi * (f(a, x_i) + g(b, x_i)))
    Reference: IEEE TIE 2018 (Hua et al.)
    """
    def __init__(self, map_type='LS', r=0.5):
        self.map_type = map_type.upper()
        self.r = float(r)

    def step(self, x, dtype=np.float64):
        x = dtype(x)
        r = dtype(self.r)
        pi = dtype(np.pi)

        if self.map_type == 'LS':
            # Logistic-Sine Map
            f_x = dtype(4) * r * x * (dtype(1) - x)
            g_x = (dtype(1) - r) * np.sin(pi * x)
            return np.sin(pi * (f_x + g_x))

        elif self.map_type == 'LT':
            # Logistic-Tent Map
            f_x = dtype(4) * r * x * (dtype(1) - x)
            tent_part = np.where(x < dtype(0.5), dtype(2) * x, dtype(2) * (dtype(1) - x))
            g_x = (dtype(1) - r) * tent_part
            return np.sin(pi * (f_x + g_x))

        elif self.map_type == 'TS':
            # Tent-Sine Map
            tent_part = np.where(x < dtype(0.5), dtype(2) * x, dtype(2) * (dtype(1) - x))
            f_x = r * tent_part
            g_x = (dtype(1) - r) * np.sin(pi * x)
            return np.sin(pi * (f_x + g_x))

        else:
            raise ValueError("Unsupported map type. Choose 'LS', 'LT', or 'TS'.")

    def generate_trajectory(self, x0=0.3, steps=1000, dtype=np.float64):
        """Generates trajectory array using specified bit-precision."""
        x = np.zeros(steps, dtype=dtype)
        x[0] = dtype(x0)
        for i in range(1, steps):
            x[i] = self.step(x[i-1], dtype=dtype)
        return x