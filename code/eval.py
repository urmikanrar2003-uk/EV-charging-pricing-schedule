"""
Evaluation script for the trained A3C EV Charging Station agent.
Compares the trained A3C policy (deterministic argmax) against a Greedy baseline
on held-out time steps.
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from A3C import Net, env, N_S, N_A, max_charging_rate, price_upper_bound, ISO_eprice
from SARSA import compute_raw_features


def select_greedy_a3c(model, s):
    """Select deterministic best (price, charging_rate) action from trained Net."""
    with torch.no_grad():
        logits, _ = model.forward(s)
        a_rate = int(torch.argmax(logits[0, 0, :max_charging_rate]).item())
        a_price = int(torch.argmax(logits[0, 0, max_charging_rate:]).item())
    return np.array([a_price, a_rate], dtype=np.int64)


def select_greedy_baseline(real_state):
    """Simple baseline: mid-price (2) and charge as many waiting EVs as possible."""
    waiting = real_state.shape[0] if real_state.size > 0 else 0
    rate = min(max_charging_rate - 1, waiting)
    return np.array([2, rate], dtype=np.int64)


def select_greedy_sarsa(real_state, t, w, f_bar):
    """Select deterministic best action using trained Hyperopia SARSA weights."""
    best_q = -float("inf")
    best_action = np.array([0, 0], dtype=np.int64)
    for a_price in range(price_upper_bound):
        for a_rate in range(max_charging_rate):
            action = np.array([a_price, a_rate], dtype=np.int64)
            f_raw, _, _ = compute_raw_features(action, real_state, t)
            f_hat = (f_raw >= f_bar).astype(np.float64)
            q_val = float(np.dot(w, f_hat))
            if q_val > best_q:
                best_q = q_val
                best_action = action
    return best_action


def run_episode(policy_fn, start_t=200, steps=200):
    s = torch.zeros((1, 1, N_S), dtype=torch.float32)
    real_state = np.array([])
    total_profit = 0.0
    prices_chosen = []
    rates_chosen = []

    for offset in range(steps):
        t = start_t + offset
        a = policy_fn(s, real_state, t)
        r, real_state, s_ = env(a.copy(), real_state, t)
        total_profit += float(np.squeeze(r))
        prices_chosen.append(int(a[0]))
        rates_chosen.append(int(a[1]))
        s = s_.reshape((1, 1, N_S)).float()

    return total_profit, np.mean(prices_chosen), np.mean(rates_chosen)


if __name__ == "__main__":
    ckpt = "../results/best_model.pth"
    if not os.path.exists(ckpt):
        ckpt = "../results/latest_model.pth"
    if not os.path.exists(ckpt):
        raise FileNotFoundError("No trained model found in ../results/. Run HSA.py first.")

    model = Net(N_S, N_A)
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    model.eval()
    print(f"Loaded model from {ckpt}\n")

    sarsa_ckpt = "../results/sarsa_weights.npz"
    has_sarsa = os.path.exists(sarsa_ckpt)
    if has_sarsa:
        sarsa_data = np.load(sarsa_ckpt)
        sarsa_w, sarsa_f_bar = sarsa_data["w"], sarsa_data["f_bar"]
        print(f"Loaded SARSA weights from {sarsa_ckpt}\n")

    test_windows = [200, 500, 800, 1100, 1400]
    a3c_profits, sarsa_profits, base_profits = [], [], []
    lines = [f"Evaluated A3C model: {ckpt}\n"]

    for start_t in test_windows:
        p_a3c, avg_price, avg_rate = run_episode(
            lambda s, rs, t: select_greedy_a3c(model, s), start_t=start_t, steps=200
        )
        p_base, _, _ = run_episode(
            lambda s, rs, t: select_greedy_baseline(rs), start_t=start_t, steps=200
        )
        a3c_profits.append(p_a3c)
        base_profits.append(p_base)
        sarsa_str = ""
        if has_sarsa:
            p_sarsa, s_price, s_rate = run_episode(
                lambda s, rs, t: select_greedy_sarsa(rs, t, sarsa_w, sarsa_f_bar),
                start_t=start_t,
                steps=200,
            )
            sarsa_profits.append(p_sarsa)
            sarsa_str = f" | SARSA (HSA): {p_sarsa:8.1f} (p={s_price:.2f}, r={s_rate:.2f})"

        line = (
            f"Test t={start_t}..{start_t+199} | "
            f"A3C: {p_a3c:8.1f} (p={avg_price:.2f}, r={avg_rate:.2f})"
            f"{sarsa_str} | Baseline: {p_base:8.1f}"
        )
        lines.append(line)
        print(line)

    summary = (
        f"\n--- Summary ---\n"
        f"Mean A3C Profit     : {np.mean(a3c_profits):.1f}\n"
        + (f"Mean SARSA Profit   : {np.mean(sarsa_profits):.1f}\n" if has_sarsa else "")
        + f"Mean Baseline Profit: {np.mean(base_profits):.1f}\n"
    )
    lines.append(summary)
    print(summary)

    os.makedirs("../results", exist_ok=True)
    with open("../results/eval_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Save comparison bar chart
    x = np.arange(len(test_windows))
    plt.figure(figsize=(10, 4.8))
    if has_sarsa:
        width = 0.25
        plt.bar(x - width, a3c_profits, width, label="Trained A3C")
        plt.bar(x, sarsa_profits, width, label="Hyperopia SARSA (HSA)")
        plt.bar(x + width, base_profits, width, label="Greedy Baseline")
    else:
        width = 0.35
        plt.bar(x - width / 2, a3c_profits, width, label="Trained A3C")
        plt.bar(x + width / 2, base_profits, width, label="Greedy Baseline")
    plt.xticks(x, [f"t={t}..{t+199}" for t in test_windows])
    plt.ylabel("Total Profit")
    plt.title("A3C vs Hyperopia SARSA (HSA) vs Greedy Baseline")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.legend()
    plt.tight_layout()
    plt.savefig("../results/eval_comparison.png", dpi=150)
    plt.close()
    print("Saved results to ../results/eval_results.txt and ../results/eval_comparison.png")

