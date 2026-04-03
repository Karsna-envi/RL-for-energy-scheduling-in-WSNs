import numpy as np
from env import WSNEnv
from agent import QLearningAgent
from dqn_agent import DQNAgent
from baseline import run_round_robin


# -------------------------------
# RUN SINGLE EPISODE (GENERIC)
# -------------------------------
def run_episode(env, agent=None, mode="rr", max_steps=500):
    state = env.reset()

    total_reward = 0
    steps = 0
    packets_delivered = 0
    total_energy_used = 0

    for _ in range(max_steps):

        prev_energy = env.energy.copy()

        # -------------------------------
        # SELECT ACTION
        # -------------------------------
        if mode == "rr":
            action = steps % env.num_nodes

        elif mode == "q":
            action = agent.act(state)

        elif mode == "dqn":
            action = agent.act(state)

        # -------------------------------
        # ENV STEP
        # -------------------------------
        next_state, reward, done = env.step(action)

        # Energy tracking
        energy_used = np.sum(prev_energy - env.energy)
        total_energy_used += energy_used

        # Packet estimation
        if reward > 0:
            packets_delivered += 1

        total_reward += reward
        steps += 1

        state = next_state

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
        "efficiency": energy_per_packet
    }


# -------------------------------
# MULTI-RUN EVALUATION
# -------------------------------
def evaluate_all(runs=10):

    results = {
        "rr": [],
        "q": [],
        "dqn": []
    }

    for run in range(runs):
        print(f"\nRun {run+1}/{runs}")

        # -------------------------------
        # ROUND ROBIN
        # -------------------------------
        env = WSNEnv()
        rr_result = run_episode(env, mode="rr")
        results["rr"].append(rr_result)

        # -------------------------------
        # Q-LEARNING
        # -------------------------------
        env = WSNEnv()
        q_agent = QLearningAgent(len(env.reset()), env.num_nodes)

        # Quick training (light)
        for _ in range(20):
            state = env.reset()
            while True:
                action = q_agent.act(state)
                next_state, reward, done = env.step(action)
                q_agent.train(state, action, reward, next_state, done)
                state = next_state
                if done:
                    break

        q_agent.set_eval_mode()

        env = WSNEnv()
        q_result = run_episode(env, q_agent, mode="q")
        results["q"].append(q_result)

        # -------------------------------
        # DQN
        # -------------------------------
        env = WSNEnv()
        dqn_agent = DQNAgent(len(env.reset()), env.num_nodes)

        # Quick training
        for _ in range(30):
            state = env.reset()
            while True:
                action = dqn_agent.act(state)
                next_state, reward, done = env.step(action)

                dqn_agent.store(state, action, reward, next_state, done)
                dqn_agent.train()

                state = next_state
                if done:
                    break

        dqn_agent.epsilon = 0.0  # evaluation mode

        env = WSNEnv()
        dqn_result = run_episode(env, dqn_agent, mode="dqn")
        results["dqn"].append(dqn_result)

    return summarize_results(results)


# -------------------------------
# SUMMARIZE RESULTS
# -------------------------------
def summarize_results(results):
    summary = {}

    for method in results:
        metrics = {
            "reward": [],
            "lifetime": [],
            "packets": [],
            "energy": [],
            "efficiency": []
        }

        for r in results[method]:
            for key in metrics:
                metrics[key].append(r[key])

        summary[method] = {
            f"{k}_mean": np.mean(v) for k, v in metrics.items()
        }

        summary[method].update({
            f"{k}_std": np.std(v) for k, v in metrics.items()
        })

    return summary


# -------------------------------
# PRINT RESULTS NICELY
# -------------------------------
def print_results(summary):
    print("\n" + "="*50)
    print(" FINAL EVALUATION RESULTS ")
    print("="*50)

    for method, data in summary.items():
        print(f"\n🔹 {method.upper()}")

        print(f"Lifetime      : {data['lifetime_mean']:.2f} ± {data['lifetime_std']:.2f}")
        print(f"Packets       : {data['packets_mean']:.2f} ± {data['packets_std']:.2f}")
        print(f"Energy Used   : {data['energy_mean']:.2f} ± {data['energy_std']:.2f}")
        print(f"Efficiency    : {data['efficiency_mean']:.4f}")


# -------------------------------
# MAIN RUN
# -------------------------------
if __name__ == "__main__":
    summary = evaluate_all(runs=10)
    print_results(summary)