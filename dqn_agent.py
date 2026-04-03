import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque

# -------------------------------
# NEURAL NETWORK
# -------------------------------
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_size)
        )

    def forward(self, x):
        return self.net(x)


# -------------------------------
# DQN AGENT (DOUBLE DQN)
# -------------------------------
class DQNAgent:
    def __init__(self, state_size, action_size):

        self.state_size = state_size
        self.action_size = action_size

        # Main + Target Networks
        self.model = DQN(state_size, action_size)
        self.target_model = DQN(state_size, action_size)
        self.target_model.load_state_dict(self.model.state_dict())

        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.loss_fn = nn.MSELoss()

        # Replay Memory
        self.memory = deque(maxlen=10000)

        # Hyperparameters
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

        self.batch_size = 64
        self.update_target_freq = 50

        self.step_count = 0

    # -------------------------------
    # ACTION SELECTION
    # -------------------------------
    def act(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)

        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state)

        return torch.argmax(q_values).item()

    # -------------------------------
    # STORE EXPERIENCE
    # -------------------------------
    def store(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    # -------------------------------
    # TRAIN (BATCH LEARNING)
    # -------------------------------
    def train(self):
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)

        states = torch.FloatTensor([b[0] for b in batch])
        actions = torch.LongTensor([b[1] for b in batch]).unsqueeze(1)
        rewards = torch.FloatTensor([b[2] for b in batch])
        next_states = torch.FloatTensor([b[3] for b in batch])
        dones = torch.FloatTensor([b[4] for b in batch])

        # Current Q values
        current_q = self.model(states).gather(1, actions).squeeze()

        # -------------------------------
        # DOUBLE DQN TARGET
        # -------------------------------
        with torch.no_grad():
            # Action selection from main network
            next_actions = torch.argmax(self.model(next_states), dim=1)

            # Q values from target network
            next_q = self.target_model(next_states).gather(
                1, next_actions.unsqueeze(1)
            ).squeeze()

            target_q = rewards + (1 - dones) * self.gamma * next_q

        # -------------------------------
        # LOSS + BACKPROP
        # -------------------------------
        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping (stability)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

        self.optimizer.step()

        # -------------------------------
        # EPSILON DECAY
        # -------------------------------
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        # -------------------------------
        # UPDATE TARGET NETWORK
        # -------------------------------
        self.step_count += 1
        if self.step_count % self.update_target_freq == 0:
            self.target_model.load_state_dict(self.model.state_dict())

    # -------------------------------
    # SAVE MODEL
    # -------------------------------
    def save(self, path="models/dqn_model.pth"):
        torch.save(self.model.state_dict(), path)

    # -------------------------------
    # LOAD MODEL
    # -------------------------------
    def load(self, path="models/dqn_model.pth"):
        self.model.load_state_dict(torch.load(path))
        self.target_model.load_state_dict(self.model.state_dict())
        self.epsilon = 0.0  # evaluation mode