import numpy as np


# -------------------------------
# ROUND ROBIN SCHEDULER
# -------------------------------
class RoundRobinScheduler:
    def __init__(self, num_nodes):
        self.num_nodes = num_nodes
        self.current = 0

    def reset(self):
        self.current = 0

    def act(self):
        action = self.current
        self.current = (self.current + 1) % self.num_nodes
        return action


# -------------------------------
# OPTIONAL: ENERGY-AWARE RR (BONUS)
# -------------------------------
class EnergyAwareRR:
    """
    Slightly smarter baseline:
    skips dead nodes and prefers higher energy nodes
    """
    def __init__(self, num_nodes):
        self.num_nodes = num_nodes
        self.current = 0

    def reset(self):
        self.current = 0

    def act(self, energy):
        # Choose next alive node with highest energy
        alive_nodes = [i for i in range(self.num_nodes) if energy[i] > 0]

        if not alive_nodes:
            return 0

        # Pick node with max energy
        return max(alive_nodes, key=lambda x: energy[x])


# -------------------------------
# SINGLE EPISODE RUN
# -------------------------------
def run_round_robin(env, max_steps=500, advanced=False, render=False, seed=None):

    if seed is not None:
        np.random.seed(seed)

    scheduler = EnergyAwareRR(env.num_nodes) if advanced else RoundRobinScheduler(env.num_nodes)

    state = env.reset()
    scheduler.reset()

    total_reward = 0
    steps = 0
    packets_delivered = 0
    total_energy_used = 0

    energy_history = []
    packet_history = []

    for _ in range(max_steps):

        prev_energy = env.energy.copy()
        prev_queue = env.queues.copy()

        # -------------------------------
        # ACTION
        # -------------------------------
        if advanced:
            action = scheduler.act(env.energy)
        else:
            action = scheduler.act()

        # -------------------------------
        # STEP
        # -------------------------------
        next_state, reward, done = env.step(action)

        # -------------------------------
        # METRIC TRACKING (ACCURATE)
        # -------------------------------

        # Energy used
        energy_used = np.sum(prev_energy - env.energy)
        total_energy_used += energy_used

        # Packets delivered (exact)
        delivered = np.sum(prev_queue - env.queues)
        packets_delivered += max(0, delivered)

        total_reward += reward
        steps += 1

        energy_history.append(env.energy.copy())
        packet_history.append(env.queues.copy())

        state = next_state

        if render:
            env.render()

        if done:
            break

    # -------------------------------
    # FINAL METRICS
    # -------------------------------
    energy_per_packet = (
        total_energy_used / packets_delivered
        if packets_delivered > 0 else 0
    )

    results = {
        "total_reward": total_reward,
        "steps": steps,
        "packets_delivered": packets_delivered,
        "total_energy_used": total_energy_used,
        "energy_per_packet": energy_per_packet,
        "energy_history": energy_history,
        "queue_history": packet_history
    }

    return results


# -------------------------------
# MULTI-RUN EVALUATION
# -------------------------------
def evaluate_round_robin(env_class, runs=10, advanced=False):

    lifetimes = []
    packets = []
    energies = []
    efficiencies = []

    for i in range(runs):
        env = env_class()

        result = run_round_robin(env, advanced=advanced, seed=i)

        lifetimes.append(result["steps"])
        packets.append(result["packets_delivered"])
        energies.append(result["total_energy_used"])
        efficiencies.append(result["energy_per_packet"])

    summary = {
        "lifetime_mean": np.mean(lifetimes),
        "lifetime_std": np.std(lifetimes),

        "packets_mean": np.mean(packets),
        "packets_std": np.std(packets),

        "energy_mean": np.mean(energies),
        "energy_std": np.std(energies),

        "efficiency_mean": np.mean(efficiencies),
        "efficiency_std": np.std(efficiencies)
    }

    return summary


# -------------------------------
# OPTIONAL: PRETTY PRINT
# -------------------------------
def print_summary(summary, title="ROUND ROBIN"):
    print("\n" + "="*50)
    print(f" {title} RESULTS ")
    print("="*50)

    print(f"Lifetime      : {summary['lifetime_mean']:.2f} ± {summary['lifetime_std']:.2f}")
    print(f"Packets       : {summary['packets_mean']:.2f} ± {summary['packets_std']:.2f}")
    print(f"Energy Used   : {summary['energy_mean']:.2f} ± {summary['energy_std']:.2f}")
    print(f"Efficiency    : {summary['efficiency_mean']:.4f} ± {summary['efficiency_std']:.4f}")