import numpy as np
import matplotlib.pyplot as plt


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


def prompt_state_names(n_states, defaults):
    raw = input(f"Enter {n_states} state names separated by commas [default={', '.join(defaults[:n_states])}]: ").strip()
    if raw == "":
        if n_states <= len(defaults):
            return defaults[:n_states]
        return defaults + [f"State_{i}" for i in range(len(defaults), n_states)]
    names = [s.strip() for s in raw.split(",") if s.strip()]
    if len(names) != n_states:
        print(f"Expected {n_states} names; using default names.")
        if n_states <= len(defaults):
            return defaults[:n_states]
        return defaults + [f"State_{i}" for i in range(len(defaults), n_states)]
    return names


def prompt_row(row_idx, state_name, n_states, default_row):
    default_str = " ".join(f"{x:g}" for x in default_row)
    while True:
        raw = input(f"Row {row_idx} ({state_name}) - {n_states} probs [default='{default_str}']: ").strip()
        if raw == "":
            row = np.array(default_row, dtype=float)
        else:
            parts = raw.replace(",", " ").split()
            if len(parts) != n_states:
                print(f"Please enter exactly {n_states} numbers.")
                continue
            try:
                row = np.array([float(p) for p in parts], dtype=float)
            except ValueError:
                print("Invalid numbers. Please enter numeric probabilities.")
                continue

        if np.any(row < 0):
            print("Probabilities cannot be negative.")
            continue
        if not np.isclose(row.sum(), 1.0, atol=1e-6):
            print(f"Row sum is {row.sum():.4f}; must equal 1.0. Try again.")
            continue
        return row


def prompt_initial_state(n_states, state_names):
    while True:
        raw = input(
            f"Initial state index (0 to {n_states - 1}, 0={state_names[0]}) [default=0]: "
        ).strip()
        if raw == "":
            idx = 0
        else:
            try:
                idx = int(raw)
            except ValueError:
                print("Invalid integer.")
                continue
        if 0 <= idx < n_states:
            vec = np.zeros(n_states, dtype=float)
            vec[idx] = 1.0
            return vec, idx
        print(f"Please enter an index between 0 and {n_states - 1}.")


# --- القيم الافتراضية للمشروع ---
default_names = ["Idle", "Processing", "Maintenance", "Failed"]
default_P = np.array([
    [0.45, 0.50, 0.04, 0.01],  # Idle
    [0.08, 0.82, 0.07, 0.03],  # Processing
    [0.30, 0.05, 0.60, 0.05],  # Maintenance
    [0.70, 0.00, 0.00, 0.30],  # Failed
], dtype=float)

# --- 1. إدخال البيانات من المستخدم ---
print("=== Enter Task 3 Markov Chain Inputs (Press Enter to keep default) ===")
n_states = prompt_int("Number of states", default=4, min_value=2)
state_names = prompt_state_names(n_states, default_names)

rows = []
for i in range(n_states):
    if i < default_P.shape[0] and n_states == default_P.shape[1]:
        def_r = default_P[i]
    else:
        def_r = np.full(n_states, 1.0 / n_states)
    rows.append(prompt_row(i, state_names[i], n_states, def_r))

P = np.vstack(rows)
init_vec, init_idx = prompt_initial_state(n_states, state_names)
num_steps = prompt_int("Number of time steps to simulate", default=20, min_value=1)

# --- 2. حساب التوزيع المستقر ---
A = np.vstack([(P.T - np.eye(n_states))[:-1], np.ones(n_states)])
b = np.zeros(n_states)
b[-1] = 1.0
pi = np.linalg.solve(A, b)
residual = np.max(np.abs(pi @ P - pi))

print("\n=== Task 3 Results: Steady-State Distribution ===")
for name, prob in zip(state_names, pi):
    print(f"{name:14s} -> Steady-state: {prob:.4f} ({prob * 100:.2f}%)")
print(f"Max balance residual: {residual:.2e}")

# --- 3. تتبع التقارب عبر الزمن ---
state_probs = np.zeros((num_steps + 1, n_states))
state_probs[0] = init_vec

for t in range(num_steps):
    state_probs[t + 1] = state_probs[t] @ P

steps = np.arange(num_steps + 1)
plt.figure(figsize=(8.5, 4.8))
for idx, name in enumerate(state_names):
    plt.plot(steps, state_probs[:, idx], marker=".", markersize=5, label=name)

plt.title(f"Markov chain convergence from {state_names[init_idx]}")
plt.xlabel("Step (minute)")
plt.ylabel("State probability")
plt.ylim(-0.05, 1.05)
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()
