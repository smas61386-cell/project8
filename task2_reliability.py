import numpy as np
import matplotlib.pyplot as plt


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


def parallel_reliability(t, lam_f, n):
    # اعتمادية نظام متوازي من n ماكينات متماثلة: 1 - (1 - exp(-lam_f * t))^n
    return 1.0 - (1.0 - np.exp(-lam_f * t)) ** n


# --- 1. إدخال البيانات من المستخدم ---
print("=== Enter Task 2 Inputs (Press Enter to keep default) ===")
failure_rate = prompt_float("Failure rate per machine (per hour)", default=0.002, min_value=0.0, strict_min=True)
obs_window = prompt_float("Observation window t (hours)", default=100.0, min_value=0.0, strict_min=True)
n_low = prompt_int("Low redundancy level (n_low)", default=2, min_value=1)
n_high = prompt_int("High redundancy level (n_high)", default=4, min_value=1)
max_machines = prompt_int("Max number of machines to plot", default=max(4, n_low, n_high), min_value=1)

# --- 2. الحسابات وطباعة النتائج ---
R_low = parallel_reliability(obs_window, failure_rate, n_low)
R_high = parallel_reliability(obs_window, failure_rate, n_high)
abs_gain = R_high - R_low
rel_gain = (abs_gain / R_low) * 100.0

print("\n=== Task 2 Results ===")
print(f"At t = {obs_window}: R(n={n_low}) = {R_low:.6f}, R(n={n_high}) = {R_high:.6f}")
print(f"Improvement: +{abs_gain:.6f} (+{rel_gain:.2f}%)")

# --- 3. رسم المنحنيات ---
t_grid = np.linspace(0, obs_window * 6.0, 300)
plt.figure(figsize=(8, 4.5))
for n in range(1, max_machines + 1):
    plt.plot(t_grid, parallel_reliability(t_grid, failure_rate, n), label=f"n = {n}")

plt.axvline(obs_window, linestyle=":", color="gray", label=f"t = {obs_window}")
plt.title("Parallel System Reliability")
plt.xlabel("Operating Time (t)")
plt.ylabel("Reliability R(t)")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
