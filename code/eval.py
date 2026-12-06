"""
Evaluation script for the trained A3C EV Charging Station agent.
Compares the trained A3C policy (deterministic argmax) against a Greedy baseline
on held-out time steps.
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from A3C import Net, env, N_S, N_A, max_charging_rate, price_upper_bound, ISO_eprice
from SARSA import compute_raw_features, binarize_features, MOVING_AVG_WINDOW
from collections import deque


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


def select_greedy_sarsa(real_state, t, w, f_hist):
    """Select deterministic best action using trained Hyperopia SARSA weights and live f_hist."""
    best_q = -float("inf")
    best_action = np.array([0, 0], dtype=np.int64)
    best_f_raw = None
    for a_price in range(price_upper_bound):
        for a_rate in range(max_charging_rate):
            action = np.array([a_price, a_rate], dtype=np.int64)
            f_raw, _, _ = compute_raw_features(action, real_state, t)
            f_hat = binarize_features(f_raw, f_hist)
            if len(w) == 4:
                f_hat = f_hat[:4]
            q_val = float(np.dot(w, f_hat))
            if q_val > best_q:
                best_q = q_val
                best_action = action
                best_f_raw = f_raw
    if best_f_raw is not None:
        for y in range(4):
            f_hist[y].append(best_f_raw[y])
    return best_action


def run_episode(policy_fn, start_t=200, steps=200):
    s = torch.zeros((1, 1, N_S), dtype=torch.float32)
    real_state = np.array([])
    total_profit = 0.0
    prices_chosen = []
    rates_chosen = []
    total_completed = 0
    total_violated = 0

    for offset in range(steps):
        t = start_t + offset
        a = policy_fn(s, real_state, t)
        r, real_state, s_, info = env(a.copy(), real_state, t, return_info=True)
        total_profit += float(np.squeeze(r))
        prices_chosen.append(int(a[0]))
        rates_chosen.append(int(a[1]))
        total_completed += info["completed"]
        total_violated += info["violated"]
        s = s_.reshape((1, 1, N_S)).float()

    departed = total_completed + total_violated
    completion_rate = (100.0 * total_completed / departed) if departed > 0 else 100.0
    return total_profit, np.mean(prices_chosen), np.mean(rates_chosen), completion_rate


if __name__ == "__main__":
    ckpt = "../results/best_model.pth"
    if not os.path.exists(ckpt):
        ckpt = "../results/latest_model.pth"
    if not os.path.exists(ckpt):
        raise FileNotFoundError("No trained model found in ../results/. Run A3C.py first.")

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
    a3c_comps, sarsa_comps, base_comps = [], [], []
    lines = [f"Evaluated A3C model: {ckpt}\n"]

    for start_t in test_windows:
        p_a3c, avg_price, avg_rate, comp_a3c = run_episode(
            lambda s, rs, t: select_greedy_a3c(model, s), start_t=start_t, steps=200
        )
        p_base, _, base_rate, comp_base = run_episode(
            lambda s, rs, t: select_greedy_baseline(rs), start_t=start_t, steps=200
        )
        a3c_profits.append(p_a3c)
        base_profits.append(p_base)
        a3c_comps.append(comp_a3c)
        base_comps.append(comp_base)
        sarsa_str = ""
        if has_sarsa:
            f_hist_eval = [deque(maxlen=MOVING_AVG_WINDOW) for _ in range(4)]
            p_sarsa, s_price, s_rate, comp_sarsa = run_episode(
                lambda s, rs, t, fh=f_hist_eval: select_greedy_sarsa(rs, t, sarsa_w, fh),
                start_t=start_t,
                steps=200,
            )
            sarsa_profits.append(p_sarsa)
            sarsa_comps.append(comp_sarsa)
            sarsa_str = (
                f" | SARSA (HSA): {p_sarsa:9.1f} "
                f"(p={s_price:.2f}, r={s_rate:.2f}, comp={comp_sarsa:5.1f}%)"
            )

        line = (
            f"Test t={start_t}..{start_t+199} | "
            f"A3C: {p_a3c:9.1f} (p={avg_price:.2f}, r={avg_rate:.2f}, comp={comp_a3c:5.1f}%)"
            f"{sarsa_str} | Baseline: {p_base:9.1f} (r={base_rate:.2f}, comp={comp_base:5.1f}%)"
        )
        lines.append(line)
        print(line)

    summary = (
        f"\n--- Summary ---\n"
        f"Mean A3C Profit         : {np.mean(a3c_profits):9.1f} | Mean Completion Rate: {np.mean(a3c_comps):5.1f}%\n"
        + (
            f"Mean SARSA Profit       : {np.mean(sarsa_profits):9.1f} | Mean Completion Rate: {np.mean(sarsa_comps):5.1f}%\n"
            if has_sarsa
            else ""
        )
        + f"Mean Baseline Profit    : {np.mean(base_profits):9.1f} | Mean Completion Rate: {np.mean(base_comps):5.1f}%\n"
    )
    lines.append(summary)
    print(summary)

    os.makedirs("../results", exist_ok=True)
    with open("../results/eval_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Save side-by-side Profit & Completion Rate comparison chart
    x = np.arange(len(test_windows))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    labels = [f"t={t}..{t+199}" for t in test_windows]

    if has_sarsa:
        width = 0.25
        ax1.bar(x - width, a3c_profits, width, label="Trained A3C")
        ax1.bar(x, sarsa_profits, width, label="Hyperopia SARSA (HSA)")
        ax1.bar(x + width, base_profits, width, label="Greedy Baseline")

        ax2.bar(x - width, a3c_comps, width, label="Trained A3C")
        ax2.bar(x, sarsa_comps, width, label="Hyperopia SARSA (HSA)")
        ax2.bar(x + width, base_comps, width, label="Greedy Baseline")
    else:
        width = 0.35
        ax1.bar(x - width / 2, a3c_profits, width, label="Trained A3C")
        ax1.bar(x + width / 2, base_profits, width, label="Greedy Baseline")

        ax2.bar(x - width / 2, a3c_comps, width, label="Trained A3C")
        ax2.bar(x + width / 2, base_comps, width, label="Greedy Baseline")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15)
    ax1.set_ylabel("Total Reward (Profit - Penalty)")
    ax1.set_title("Net Profit Comparison")
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.legend()

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15)
    ax2.set_ylabel("Charging Completion Rate (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("EV Charging Completion Rate (%)")
    ax2.legend()

    plt.suptitle("A3C vs Hyperopia SARSA (HSA) vs Greedy Baseline (With Deadline Penalty)")
    plt.tight_layout()
    plt.savefig("../results/eval_comparison.png", dpi=150)
    plt.close()
    print("Saved results to ../results/eval_results.txt and ../results/eval_comparison.png")

