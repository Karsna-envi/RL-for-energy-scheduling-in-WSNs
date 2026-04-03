import matplotlib.pyplot as plt
import numpy as np


# -------------------------------
# 1. TRAINING CURVE
# -------------------------------
def plot_training_rewards(rewards, moving_avg=None):
    plt.figure()

    plt.plot(rewards, label="Rewards")

    if moving_avg is not None:
        plt.plot(moving_avg, label="Moving Average (10)", linewidth=2)

    plt.xlabel("Episodes")
    plt.ylabel("Reward")
    plt.title("Training Performance (DQN)")
    plt.legend()
    plt.grid()

    plt.show()


# -------------------------------
# 2. ENERGY OVER TIME (MULTI NODE)
# -------------------------------
def plot_energy_history(energy_history):
    plt.figure()

    energy_history = np.array(energy_history)  # shape: (steps, nodes)

    num_nodes = energy_history.shape[1]

    for i in range(num_nodes):
        plt.plot(energy_history[:, i], label=f"Node {i}")

    plt.xlabel("Time Steps")
    plt.ylabel("Energy")
    plt.title("Energy Depletion Over Time")
    plt.legend()
    plt.grid()

    plt.show()


# -------------------------------
# 3. BAR COMPARISON (RR vs Q vs DQN)
# -------------------------------
def plot_comparison(summary):
    methods = list(summary.keys())

    lifetime = [summary[m]["lifetime_mean"] for m in methods]
    packets = [summary[m]["packets_mean"] for m in methods]
    energy = [summary[m]["energy_mean"] for m in methods]

    x = np.arange(len(methods))

    plt.figure()
    plt.bar(x - 0.2, lifetime, width=0.2, label="Lifetime")
    plt.bar(x, packets, width=0.2, label="Packets")
    plt.bar(x + 0.2, energy, width=0.2, label="Energy")

    plt.xticks(x, methods)
    plt.title("Performance Comparison")
    plt.legend()
    plt.grid()

    plt.show()


# -------------------------------
# 4. EFFICIENCY COMPARISON
# -------------------------------
def plot_efficiency(summary):
    methods = list(summary.keys())

    efficiency = [summary[m]["efficiency_mean"] for m in methods]

    plt.figure()
    plt.bar(methods, efficiency)

    plt.xlabel("Method")
    plt.ylabel("Energy per Packet")
    plt.title("Energy Efficiency Comparison")

    plt.grid()
    plt.show()


# -------------------------------
# 5. LIFETIME DISTRIBUTION (BOXPLOT)
# -------------------------------
def plot_lifetime_distribution(results):
    data = []

    labels = []

    for method in results:
        lifetimes = [r["lifetime"] for r in results[method]]
        data.append(lifetimes)
        labels.append(method)

    plt.figure()
    plt.boxplot(data, labels=labels)

    plt.title("Network Lifetime Distribution")
    plt.ylabel("Steps (Lifetime)")
    plt.grid()

    plt.show()


# -------------------------------
# 6. SMOOTHED CURVE (UTILITY)
# -------------------------------
def moving_average(data, window=10):
    return np.convolve(data, np.ones(window)/window, mode='valid')