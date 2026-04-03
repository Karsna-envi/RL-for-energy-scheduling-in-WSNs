import numpy as np
import matplotlib.pyplot as plt
from env import WSNEnv
from baseline import run_round_robin


# -------------------------------
# CONFIG
# -------------------------------
EPISODES = 50
MAX_STEPS = 500


# -------------------------------
# STORAGE
# -------------------------------
lifetime_history = []
packets_history = []
energy_history = []
efficiency_history = []


# -------------------------------
# RUN SIMULATION
# -------------------------------
for ep in range(EPISODES):

    env = WSNEnv()

    result = run_round_robin(env, max_steps=MAX_STEPS, seed=ep)

    lifetime_history.append(result["steps"])
    packets_history.append(result["packets_delivered"])
    energy_history.append(result["total_energy_used"])
    efficiency_history.append(result["energy_per_packet"])

    print(f"Episode {ep+1}/{EPISODES} | Lifetime: {result['steps']} | Packets: {result['packets_delivered']}")


# -------------------------------
# MOVING AVERAGE
# -------------------------------
def moving_avg(data, window=5):
    return np.convolve(data, np.ones(window)/window, mode='valid')


lifetime_avg = moving_avg(lifetime_history)
packets_avg = moving_avg(packets_history)


# -------------------------------
# PLOT RESULTS
# -------------------------------
plt.figure()

plt.subplot(2, 1, 1)
plt.plot(lifetime_history, label="Lifetime")
plt.plot(range(len(lifetime_avg)), lifetime_avg, label="Avg Lifetime", linewidth=2)
plt.title("Baseline (Round Robin) - Lifetime")
plt.legend()
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(packets_history, label="Packets")
plt.plot(range(len(packets_avg)), packets_avg, label="Avg Packets", linewidth=2)
plt.title("Baseline - Packet Delivery")
plt.legend()
plt.grid()

plt.tight_layout()
plt.show()


# -------------------------------
# SUMMARY
# -------------------------------
print("\n" + "="*50)
print(" BASELINE SUMMARY ")
print("="*50)

print(f"Avg Lifetime   : {np.mean(lifetime_history):.2f} ± {np.std(lifetime_history):.2f}")
print(f"Avg Packets    : {np.mean(packets_history):.2f} ± {np.std(packets_history):.2f}")
print(f"Avg Energy     : {np.mean(energy_history):.2f} ± {np.std(energy_history):.2f}")
print(f"Avg Efficiency : {np.mean(efficiency_history):.4f}")