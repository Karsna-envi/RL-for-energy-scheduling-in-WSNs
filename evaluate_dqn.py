import numpy as np
from env import WSNEnv
from dqn_agent import DQNAgent


# -------------------------------
# RUN SINGLE DQN EPISODE
# -------------------------------
def run_dqn_episode(agent, env, max_steps=500, render=False):
    state = env.reset()

    total_reward = 0
    steps = 0
    packets_delivered = 0
    total_energy_used = 0

    energy_history = []

    for _ in range(max_steps):

        prev_energy = env.energy.copy()

        # Action from trained DQN
        action = agent.act(state)

        next_state, reward, done = env.step(action)

        # Energy tracking
        energy_used = np.sum(prev_energy - env.energy)
        total_energy_used += energy_used

        # Packet estimation
        if reward > 0:
            packets_delivered += 1

        total_reward += reward
        steps += 1

        energy_history.append(env.energy.copy())

        state = next_state

        if render:
            env.render()

        if done:
            break

    # -------------------------------
    # METRICS
    # -------------------------------
    energy_per_packet = (
        total_energy_used / packets_delivered
        if packets_delivered > 0 else 0
    )

    return {
        "reward": total_reward,
        "lifetime": steps,
        "packets": packets_delivered,
        "energy": total_energy_used,
        "efficiency": energy_per_packet,
        "energy_history": energy_history
    }


# -------------------------------
# MULTI-RUN EVALUATION
# -------------------------------
def evaluate_dqn(model_path="dqn_model.pth", runs=10):

    lifetimes = []
    packets = []
    energies = []
    efficiencies = []
    rewards = []

    for run in range(runs):
        print(f"\nRun {run+1}/{runs}")

        env = WSNEnv()

        state_size = len(env.reset())
        action_size = env.num_nodes

        agent = DQNAgent(state_size, action_size)

        # -------------------------------
        # LOAD TRAINED MODEL
        # -------------------------------
        try:
            agent.load(model_path)
            print("Model loaded successfully.")
        except:
            print("⚠️ Model not found! Running with untrained agent.")

        # Ensure no randomness during evaluation
        agent.epsilon = 0.0

        result = run_dqn_episode(agent, env)

        lifetimes.append(result["lifetime"])
        packets.append(result["packets"])
        energies.append(result["energy"])
        efficiencies.append(result["efficiency"])
        rewards.append(result["reward"])

    # -------------------------------
    # SUMMARY
    # -------------------------------
    summary = {
        "lifetime_mean": np.mean(lifetimes),
        "lifetime_std": np.std(lifetimes),

        "packets_mean": np.mean(packets),
        "packets_std": np.std(packets),

        "energy_mean": np.mean(energies),
        "energy_std": np.std(energies),

        "efficiency_mean": np.mean(efficiencies),
        "efficiency_std": np.std(efficiencies),

        "reward_mean": np.mean(rewards),
        "reward_std": np.std(rewards)
    }

    return summary


# -------------------------------
# PRINT RESULTS CLEANLY
# -------------------------------
def print_dqn_results(summary):
    print("\n" + "="*50)
    print(" DQN EVALUATION RESULTS ")
    print("="*50)

    print(f"Lifetime      : {summary['lifetime_mean']:.2f} ± {summary['lifetime_std']:.2f}")
    print(f"Packets       : {summary['packets_mean']:.2f} ± {summary['packets_std']:.2f}")
    print(f"Energy Used   : {summary['energy_mean']:.2f} ± {summary['energy_std']:.2f}")
    print(f"Efficiency    : {summary['efficiency_mean']:.4f} ± {summary['efficiency_std']:.4f}")
    print(f"Reward        : {summary['reward_mean']:.2f} ± {summary['reward_std']:.2f}")


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    summary = evaluate_dqn(model_path="dqn_model.pth", runs=10)
    print_dqn_results(summary)