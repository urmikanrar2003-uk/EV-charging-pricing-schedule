"""
Hyperopia SARSA Algorithm (HSA) from:
S. Wang, S. Bi, and Y. A. Zhang, "Reinforcement Learning for Real-Time Pricing
and Scheduling Control in EV Charging Stations," IEEE TII, 2021.

Uses the exact same Python `env()` from A3C.py so it can be directly compared
against the A3C model in eval.py.
"""

import os
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from A3C import env, max_charging_rate, price_upper_bound, ISO_eprice, GAMMA, theta1, theta2

MAX_EP = 300
MAX_EP_STEP = 200
EPSILON = 0.1
MOVING_AVG_WINDOW = 20


def compute_raw_features(action, residual_demand, t):
    """
    Simulate one step on a copy of residual_demand to obtain the reward
    and the 4 paper features (f1, f2, f3, f4) without mutating real state.
    """
    rs_copy = residual_demand.copy() if residual_demand.size > 0 else np.array([])
    reward_output, next_rs, s_ = env(action.copy(), rs_copy, t)
    f1 = float(s_[0].item()) * 20.0                             # EV payment revenue (unscaled from s_[0])
    f2 = -float(action[1]) * float(ISO_eprice[t].item())        # -c_t * e_t (electricity cost)
    # Use exact unclamped paper features f3, f4 from next_rs
    if next_rs.shape[0] > 0:
        max_p = float(np.max(next_rs[:, 1]))
        f3 = -float(np.sum(next_rs[:, 0] * (max_p - next_rs[:, 1]) * theta1))
        f4 = -float(np.sum(next_rs[:, 0] * np.power(theta2, next_rs[:, 1])))
    else:
        f3, f4 = 0.0, 0.0
    return np.array([f1, f2, f3, f4], dtype=np.float64), float(np.squeeze(reward_output)), next_rs


def binarize_features(f_raw, f_hist):
    """Eq. (18)-(19): f_hat_y = 1 if f_y >= moving_average(f_y, last 20), else 0, plus bias 1.0."""
    f_hat = np.zeros(5, dtype=np.float64)
    for y in range(4):
        f_bar = np.mean(f_hist[y]) if len(f_hist[y]) > 0 else 0.0
        f_hat[y] = 1.0 if f_raw[y] >= f_bar else 0.0
    f_hat[4] = 1.0  # baseline value offset so feature weights keep true sign under negative rewards
    return f_hat


def select_action_sarsa(residual_demand, t, w, f_hist, epsilon=EPSILON):
    """Epsilon-greedy action selection over all (price, charging_rate) pairs."""
    if np.random.rand() < epsilon:
        a_price = np.random.randint(0, price_upper_bound)
        a_rate = np.random.randint(0, max_charging_rate)
        action = np.array([a_price, a_rate], dtype=np.int64)
        f_raw, _, _ = compute_raw_features(action, residual_demand, t)
        f_hat = binarize_features(f_raw, f_hist)
        return action, f_raw, f_hat

    best_q = -float("inf")
    best_action = None
    best_f_raw = None
    best_f_hat = None

    for a_price in range(price_upper_bound):
        for a_rate in range(max_charging_rate):
            action = np.array([a_price, a_rate], dtype=np.int64)
            f_raw, _, _ = compute_raw_features(action, residual_demand, t)
            f_hat = binarize_features(f_raw, f_hist)
            q_val = float(np.dot(w, f_hat))
            if q_val > best_q:
                best_q = q_val
                best_action = action
                best_f_raw = f_raw
                best_f_hat = f_hat

    return best_action, best_f_raw, best_f_hat


def train_sarsa():
    os.makedirs("../results", exist_ok=True)
    w = np.zeros(5, dtype=np.float64)
    f_hist = [deque(maxlen=MOVING_AVG_WINDOW) for _ in range(4)]

    moving_avg_r = 0.0
    res = []
    global_step = 1

    for ep in range(1, MAX_EP + 1):
        real_state = np.array([])
        ep_r = 0.0

        # Choose initial action A_0
        action, f_raw, f_hat = select_action_sarsa(real_state, 0, w, f_hist, EPSILON)

        for t in range(MAX_EP_STEP):
            # Execute A_t and observe reward + next state S_{t+1}
            r, next_real_state, _ = env(action.copy(), real_state, t)
            r = float(np.squeeze(r))
            ep_r += r

            # Update moving averages f_bar_y
            for y in range(4):
                f_hist[y].append(f_raw[y])

            # Choose next action A_{t+1} (on-policy SARSA)
            if t < MAX_EP_STEP - 1:
                next_action, next_f_raw, next_f_hat = select_action_sarsa(
                    next_real_state, t + 1, w, f_hist, EPSILON
                )
                q_next = float(np.dot(w, next_f_hat))
            else:
                next_action, next_f_raw, next_f_hat = None, None, None
                q_next = 0.0

            # Algorithm 1 weight update: alpha_t = 1 / sqrt(t)
            alpha_t = 1.0 / np.sqrt(global_step)
            q_curr = float(np.dot(w, f_hat))
            td_error = r + GAMMA * q_next - q_curr
            w = w + alpha_t * td_error * f_hat

            real_state = next_real_state
            action = next_action
            f_raw = next_f_raw
            f_hat = next_f_hat
            global_step += 1

        if moving_avg_r == 0.0:
            moving_avg_r = ep_r
        else:
            moving_avg_r = moving_avg_r * 0.99 + ep_r * 0.01
        res.append(moving_avg_r)

        if ep % 50 == 0 or ep == 1:
            print(f"SARSA Ep: {ep:4d} | Ep_r: {moving_avg_r:8.1f} | w: {np.round(w, 2)}", flush=True)

    # Save weights and final moving-average thresholds
    f_bar_final = np.array([np.mean(f_hist[y]) for y in range(4)], dtype=np.float64)
    np.savez("../results/sarsa_weights.npz", w=w, f_bar=f_bar_final)
    print(f"\nSaved SARSA weights to ../results/sarsa_weights.npz (w={np.round(w, 2)})")

    plt.figure(figsize=(8, 4.5))
    plt.plot(res)
    plt.ylabel("Moving average ep reward")
    plt.xlabel("Episode")
    plt.title("Hyperopia SARSA (HSA) Training - EV Charging Station")
    plt.tight_layout()
    plt.savefig("../results/sarsa_training_reward.png", dpi=150)
    plt.close()
    print("Saved training curve to ../results/sarsa_training_reward.png")


if __name__ == "__main__":
    train_sarsa()

