import math
import numpy as np
import matplotlib.pyplot as plt


def mmc(lam, mu, c, server_cost=30.0, queue_cost=20.0, sla_target=1.0):
    a = lam / mu
    rho = a / c
    if rho >= 1.0:
        raise ValueError("Unstable queue: require lambda < c * mu")
    s = sum((a ** k) / math.factorial(k) for k in range(c))
    s += (a ** c) / (math.factorial(c) * (1.0 - rho))
    p0 = 1.0 / s
    C = ((a ** c) / (math.factorial(c) * (1.0 - rho))) * p0  # Erlang-C
    Lq = C * rho / (1.0 - rho)
    Wq = Lq / lam
    W = Wq + 1.0 / mu
    L = Lq + a
    theta = c * mu - lam
    p95 = math.log(C / 0.05) / theta if C > 0.05 else 0.0
    p_wait_over_sla = C * math.exp(-theta * sla_target)
    total_cost = server_cost * c + queue_cost * Lq
    return dict(
        rho=rho, p0=p0, C=C, Lq=Lq, Wq=Wq, W=W, L=L,
        p95=p95, p_over_sla=p_wait_over_sla, cost=total_cost
    )


def simulate_queue(mean_ia, mu, c, n_jobs, warmup, seed):
    """FCFS multi-server queue using each server's next-free time."""
    rr = np.random.default_rng(seed)
    ia = -mean_ia * np.log1p(-rr.random(n_jobs))
    service = -(1.0 / mu) * np.log1p(-rr.random(n_jobs))
    arrivals = np.cumsum(ia)

    free_at = np.zeros(c)
    waits = np.empty(n_jobs)
    for i, arrival in enumerate(arrivals):
        j = int(np.argmin(free_at))
        start = max(arrival, free_at[j])
        waits[i] = start - arrival
        free_at[j] = start + service[i]
    return waits[warmup:]


def get_float(prompt, min_val=None, strictly_positive=False, default=None):
    while True:
        raw = input(prompt).strip()
        if not raw and default is not None:
            return float(default)
        try:
            val = float(raw)
            if math.isnan(val) or math.isinf(val):
                print("Please enter a finite number.")
                continue
            if strictly_positive and val <= 0:
                print("Value must be greater than 0.")
                continue
            if min_val is not None and val < min_val:
                print(f"Value must be greater than or equal to {min_val}.")
                continue
            return val
        except ValueError:
            print("Invalid input. Please enter a valid number.")


def get_int(prompt, min_val=0, default=None, allow_none=False):
    while True:
        raw = input(prompt).strip()
        if not raw:
            if allow_none:
                return None
            if default is not None:
                return int(default)
        try:
            val = int(raw)
            if val < min_val:
                print(f"Please enter an integer greater than or equal to {min_val}.")
                continue
            return val
        except ValueError:
            print("Invalid input. Please enter a valid integer.")


def get_int_list(prompt, default, min_val=1):
    while True:
        raw = input(prompt).strip()
        if not raw:
            return list(default)
        tokens = raw.replace(",", " ").split()
        try:
            vals = [int(x) for x in tokens]
            if not vals or any(v < min_val for v in vals):
                print(f"Please enter integers greater than or equal to {min_val}.")
                continue
            return sorted(set(vals))
        except ValueError:
            print("Invalid input. Please enter integers separated by spaces or commas.")


def main():
    print("=== Enter Queueing Simulation Inputs (press Enter for defaults) ===")
    mean_ia = get_float("Mean interarrival time in minutes [default 2.0]: ", strictly_positive=True, default=2.0)
    mu = get_float("Service rate per server (jobs/min) [default 0.65]: ", strictly_positive=True, default=0.65)
    c_vals = get_int_list("Server counts to evaluate [default 1 2 3 4]: ", default=[1, 2, 3, 4], min_val=1)
    sla_target = get_float("SLA wait threshold in minutes [default 1.0]: ", min_val=0.0, default=1.0)
    server_cost = get_float("Cost per server ($/hour) [default 30.0]: ", min_val=0.0, default=30.0)
    queue_cost = get_float("Holding cost per waiting job in queue ($/hour) [default 20.0]: ", min_val=0.0, default=20.0)

    print("\n--- Single-Server (M/M/1) Simulation Settings ---")
    n_jobs_1 = get_int("Total jobs for M/M/1 simulation [default 200000]: ", min_val=2, default=200_000)
    warmup_1 = get_int("Warm-up jobs to discard for M/M/1 [default 20000]: ", min_val=0, default=20_000)
    if warmup_1 >= n_jobs_1:
        print("Warm-up jobs must be less than total jobs; setting warm-up to 0.")
        warmup_1 = 0
    seed_1 = get_int("Random seed for M/M/1 (or blank for random) [default 101]: ", min_val=0, default=101, allow_none=True)

    print("\n--- Multi-Server (M/M/c) Replication Settings ---")
    sim_c_vals = get_int_list("Server counts for replicated simulation [default 2 3]: ", default=[2, 3], min_val=1)
    n_reps = get_int("Number of replications per server count [default 30]: ", min_val=2, default=30)
    n_jobs_c = get_int("Jobs per replication [default 30000]: ", min_val=2, default=30_000)
    warmup_c = get_int("Warm-up jobs per replication [default 3000]: ", min_val=0, default=3_000)
    if warmup_c >= n_jobs_c:
        print("Warm-up jobs must be less than jobs per replication; setting warm-up to 0.")
        warmup_c = 0
    base_seed = get_int("Base seed for replications (or blank for random) [default 1000]: ", min_val=0, default=1000, allow_none=True)

    lam = 1.0 / mean_ia

    print("\n=== Part Two: M/M/1 and M/M/c Queueing Performance ===")
    valid_c_vals = []
    for c in c_vals:
        try:
            res = mmc(lam, mu, c, server_cost=server_cost, queue_cost=queue_cost, sla_target=sla_target)
            valid_c_vals.append(c)
            sla = "Yes" if res["p95"] <= sla_target else "No"
            print(
                f"c={c} | rho={res['rho']:.4f} | P(wait)={res['C']:.4f} | "
                f"Lq={res['Lq']:.4f} | Wq={res['Wq']:.4f}m | W={res['W']:.4f}m | "
                f"95th={res['p95']:.3f}m | Cost=${res['cost']:.2f}/h | SLA={sla}"
            )
        except ValueError as err:
            print(f"c={c} | {err}")

    # M/M/1 discrete-event simulation
    if lam < mu:
        w1 = simulate_queue(mean_ia, mu, 1, n_jobs_1, warmup_1, seed_1)
        print(f"\nM/M/1 Simulation -> Mean Wq: {w1.mean():.4f} min (Theory: {mmc(lam, mu, 1)['Wq']:.4f} min)")
    else:
        print("\nM/M/1 Simulation skipped: system unstable (lambda >= mu).")

    # M/M/c replications
    sim_positive_waits = {}
    for c in sim_c_vals:
        if lam >= c * mu:
            print(f"\nM/M/{c} simulation skipped: unstable queue (lambda >= {c}*mu).")
            continue

        estimates = []
        pos_waits_all = []
        for rep in range(n_reps):
            rep_seed = None if base_seed is None else base_seed + 10 * rep + c
            waits = simulate_queue(mean_ia, mu, c, n_jobs_c, warmup_c, rep_seed)
            estimates.append([
                waits.mean(),
                waits.mean() + (1.0 / mu),
                (waits > 0.0).mean(),
                (waits > sla_target).mean(),
            ])
            pos_waits_all.append(waits[waits > 0.0])

        concat_pos = np.concatenate(pos_waits_all) if pos_waits_all else np.array([])
        if concat_pos.size > 0:
            sim_positive_waits[c] = concat_pos

        est_arr = np.asarray(estimates)
        mean_est = est_arr.mean(axis=0)
        se = est_arr.std(axis=0, ddof=1) / math.sqrt(len(est_arr))
        hw = 2.045 * se if n_reps == 30 else 1.96 * se

        print(f"\nM/M/{c} ({n_reps} replications):")
        print(f"  Wq     = {mean_est[0]:.4f} [CI: {mean_est[0]-hw[0]:.4f}, {mean_est[0]+hw[0]:.4f}]")
        print(f"  W      = {mean_est[1]:.4f} [CI: {mean_est[1]-hw[1]:.4f}, {mean_est[1]+hw[1]:.4f}]")
        print(f"  P(wait)= {mean_est[2]:.4f} | P(Wq > {sla_target:g} min) = {mean_est[3]:.4f}")

    # Plots: Positive waiting-time distributions & Hourly cost
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    grid = np.linspace(0.0, 12.0, 300)
    palette = [
        ("tab:blue", "tab:orange"),
        ("tab:green", "tab:red"),
        ("tab:purple", "tab:brown"),
    ]
    if sim_positive_waits:
        for idx, c in enumerate(sorted(sim_positive_waits.keys())):
            color_sim, color_th = palette[idx % len(palette)]
            axes[0].hist(
                sim_positive_waits[c], bins=45, density=True, histtype="step",
                linewidth=1.8, color=color_sim, label=f"c={c} simulated positive waits"
            )
            theta = c * mu - lam
            axes[0].plot(grid, theta * np.exp(-theta * grid), linestyle="--", color=color_th, label=f"c={c} conditional theory")
    else:
        axes[0].text(0.5, 0.5, "No stable M/M/c simulation data", ha="center", va="center", transform=axes[0].transAxes)

    axes[0].set_title("Positive waiting-time distributions")
    axes[0].set_xlabel("Positive waiting time (min)")
    axes[0].set_ylabel("Conditional density")
    axes[0].legend()

    if valid_c_vals:
        costs = [mmc(lam, mu, c, server_cost=server_cost, queue_cost=queue_cost, sla_target=sla_target)["cost"] for c in valid_c_vals]
        axes[1].bar([str(c) for c in valid_c_vals], costs, width=0.6)
    else:
        axes[1].text(0.5, 0.5, "No stable server counts", ha="center", va="center", transform=axes[1].transAxes)

    axes[1].set_title("Hourly cost by server count")
    axes[1].set_xlabel("Number of parallel machines / servers")
    axes[1].set_ylabel("Illustrative cost ($/hour)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
    