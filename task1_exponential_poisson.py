import math
import numpy as np
import matplotlib.pyplot as plt


class InverseTransformGenerator:
    """Generate Uniform(0,1) and Exponential(mean) variates."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def uniform(self, n):
        return self.rng.random(n)

    def exponential(self, mean, n):
        u = self.uniform(n)
        return -mean * np.log1p(-u)


def prompt_float(message, default, min_value=None, strict_min=False):
    while True:
        raw = input(f"{message} [default={default}]: ").strip()
        if raw == "":
            return float(default)
        try:
            val = float(raw)
            if min_value is not None:
                if strict_min and val <= min_value:
                    print(f"Please enter a value strictly greater than {min_value}.")
                    continue
                if not strict_min and val < min_value:
                    print(f"Please enter a value greater than or equal to {min_value}.")
                    continue
            return val
        except ValueError:
            print("Invalid number. Please enter a valid numeric value.")


def prompt_int(message, default, min_value=1):
    while True:
        raw = input(f"{message} [default={default}]: ").strip()
        if raw == "":
            return int(default)
        try:
            val = int(raw)
            if val < min_value:
                print(f"Please enter an integer >= {min_value}.")
                continue
            return val
        except ValueError:
            print("Invalid integer. Please enter a whole number.")


# --- 1. إدخال البيانات من المستخدم ---
print("=== Enter Task 1 Inputs (Press Enter to keep default) ===")
MEAN_IA = prompt_float("Mean interarrival time (minutes)", default=2.0, min_value=0.0, strict_min=True)
N_SAMPLE = prompt_int("Sample size (number of jobs)", default=10000, min_value=1)
INTERVAL = prompt_float("Poisson interval length (minutes)", default=10.0, min_value=0.0, strict_min=True)
K_THRESH = prompt_int("Threshold k for P(N > k)", default=8, min_value=0)
GAP = prompt_float("Minimum gap (minutes) for P(T >= gap)", default=4.0, min_value=0.0, strict_min=False)
seed = prompt_int("Random seed", default=20261206, min_value=0)

rng = InverseTransformGenerator(seed=seed)
lam = 1.0 / MEAN_IA

# --- 2. توليد أزمنة الوصول وحساب تكرارات بواسون ---
interarrival = rng.exponential(MEAN_IA, N_SAMPLE)
arrival_times = np.cumsum(interarrival)

n_windows = int(arrival_times[-1] // INTERVAL)
counts = np.bincount(
    (arrival_times[arrival_times < n_windows * INTERVAL] // INTERVAL).astype(int),
    minlength=n_windows,
)

# --- 3. القيم النظرية مقابل التجريبية ---
p_gt_theory = 1.0 - sum(
    math.exp(-lam * INTERVAL) * ((lam * INTERVAL) ** k) / math.factorial(k)
    for k in range(K_THRESH + 1)
)
p_gt_emp = np.mean(counts > K_THRESH)

p_gap_theory = math.exp(-lam * GAP)
p_gap_emp = np.mean(interarrival >= GAP)

print("\n=== Task 1: Inverse Transform, Exponential Data & Poisson Model ===")
print(f"Sample mean: {interarrival.mean():.4f} min (Theory: {MEAN_IA:.4f})")
print(f"Sample variance: {interarrival.var(ddof=1):.4f} min^2 (Theory: {MEAN_IA**2:.4f})")
print(f"Implied arrival rate: {1.0 / interarrival.mean():.4f} job/min (Theory: {lam:.4f})")
print(f"P(N > {K_THRESH}) in {INTERVAL:g} min -> Theory: {p_gt_theory:.4f} | Empirical: {p_gt_emp:.4f}")
print(f"P(T >= {GAP:g} min)        -> Theory: {p_gap_theory:.4f} | Empirical: {p_gap_emp:.4f}")
print(f"Count mean / var per {INTERVAL:g}m -> Theory: {lam*INTERVAL:g} / {lam*INTERVAL:g} | Empirical: {counts.mean():.3f} / {counts.var(ddof=1):.3f}")

# --- 4. الرسوم البيانية ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].hist(interarrival, bins=45, density=True, alpha=0.65, label="Simulated")
grid = np.linspace(0, interarrival.max(), 300)
axes[0].plot(grid, lam * np.exp(-lam * grid), color="tab:orange", linewidth=2, label="Exponential theory")
axes[0].set_title("Exponential interarrival times")
axes[0].set_xlabel("Interarrival time (min)")
axes[0].set_ylabel("Density")
axes[0].legend()

max_k = max(int(counts.max()) if len(counts) > 0 else 0, 13)
ks = np.arange(0, max_k + 1)
emp_pmf = np.array([np.mean(counts == k) for k in ks]) if len(counts) > 0 else np.zeros_like(ks, dtype=float)
theo_pmf = np.array([math.exp(-lam * INTERVAL) * ((lam * INTERVAL) ** k) / math.factorial(k) for k in ks])

width = 0.4
axes[1].bar(ks - width / 2, emp_pmf, width=width, label="Simulated")
axes[1].bar(ks + width / 2, theo_pmf, width=width, label=f"Poisson({lam*INTERVAL:g})")
axes[1].set_title("Poisson arrivals: simulation vs theory")
axes[1].set_xlabel(f"Arrivals per {INTERVAL:g}-minute interval")
axes[1].set_ylabel("Probability")
axes[1].legend()

plt.tight_layout()
plt.show()
