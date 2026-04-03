import numpy as np
import matplotlib.pyplot as plt
from env import WSNEnv
from dqn_agent import DQNAgent


# -------------------------------
# INITIAL SETUP
# -------------------------------
env = WSNEnv(num_nodes=5)

state_size = len(env.reset())
action_size = env.num_nodes

agent = DQNAgent(state_size, action_size)

episodes = 200
max_steps = 500

# Tracking
rewards_history = []
moving_avg = []

# -------------------------------
# TRAINING LOOP
# -------------------------------
for ep in range(episodes):

    state = env.reset()
    total_reward = 0

    for step in range(max_steps):

        action = agent.act(state)

        next_state, reward, done = env.step(action)

        agent.store(state, action, reward, next_state, done)
        agent.train()

        state = next_state
        total_reward += reward

        if done:
            break

    rewards_history.append(total_reward)

    # Moving average (last 10 episodes)
    if len(rewards_history) >= 10:
        avg = np.mean(rewards_history[-10:])
        moving_avg.append(avg)
    else:
        moving_avg.append(total_reward)

    # Print progress
    print(f"Episode {ep+1}/{episodes} | Reward: {total_reward:.2f} | Epsilon: {agent.epsilon:.3f}")

# -------------------------------
# SAVE MODEL
# -------------------------------
agent.save("dqn_model.pth")

print("\nTraining complete. Model saved as dqn_model.pth")

# -------------------------------
# PLOT RESULTS
# -------------------------------
plt.figure()

plt.plot(rewards_history, label="Rewards")
plt.plot(moving_avg, label="Moving Avg (10)", linewidth=2)

plt.xlabel("Episodes")
plt.ylabel("Reward")
plt.title("DQN Training Performance")
plt.legend()

plt.grid()

plt.show()
import torch

torch.save(agent.model.state_dict(), "dqn_model.pth")
print("✅ DQN model saved")