import numpy as np
import matplotlib.pyplot as plt
import pickle

from env import WSNEnv
from agent import QLearningAgent


# -------------------------------
# CONFIG
# -------------------------------
EPISODES = 200
MAX_STEPS = 500

EPSILON_DECAY = 0.995
MIN_EPSILON = 0.05


# -------------------------------
# INIT
# -------------------------------
env = WSNEnv()
state_size = len(env.reset())
action_size = env.num_nodes

agent = QLearningAgent(state_size, action_size)

rewards = []


# -------------------------------
# TRAINING LOOP
# -------------------------------
for episode in range(EPISODES):

    state = env.reset()
    total_reward = 0

    for step in range(MAX_STEPS):

        # Select action
        action = agent.act(state)

        # Environment step
        next_state, reward, done = env.step(action)

        # Train agent
        agent.train(state, action, reward, next_state, done)

        state = next_state
        total_reward += reward

        if done:
            break

    # -------------------------------
    # EPSILON DECAY (IMPORTANT)
    # -------------------------------
    agent.epsilon = max(MIN_EPSILON, agent.epsilon * EPSILON_DECAY)

    rewards.append(total_reward)

    print(f"Episode {episode+1}/{EPISODES} | Reward: {total_reward:.2f} | Epsilon: {agent.epsilon:.3f}")


# -------------------------------
# SAVE Q-TABLE
# -------------------------------
with open("q_table.pkl", "wb") as f:
    pickle.dump(agent.q_table, f)

print("\n✅ Q-table saved as q_table.pkl")


# -------------------------------
# MOVING AVERAGE
# -------------------------------
def moving_average(data, window=10):
    return np.convolve(data, np.ones(window)/window, mode='valid')


avg_rewards = moving_average(rewards)


# -------------------------------
# PLOT TRAINING
# -------------------------------
plt.figure()

plt.plot(rewards, label="Reward")
plt.plot(range(len(avg_rewards)), avg_rewards, label="Moving Avg", linewidth=2)

plt.xlabel("Episodes")
plt.ylabel("Reward")
plt.title("Q-Learning Training Curve")

plt.legend()
plt.grid()

plt.show()