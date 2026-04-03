import numpy as np
import random
import pickle


class QLearningAgent:
    def __init__(self, state_size, action_size, bins=10):
        self.action_size = action_size
        self.bins = bins

        # Q-table (dictionary for flexibility)
        self.q_table = {}

        # Hyperparameters
        self.alpha = 0.1      # learning rate
        self.gamma = 0.95     # discount factor
        self.epsilon = 1.0    # exploration
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

    # -------------------------------
    # DISCRETIZATION (VERY IMPORTANT)
    # -------------------------------
    def discretize(self, state):
        # Convert continuous state → discrete bins
        return tuple((state * self.bins).astype(int))

    # -------------------------------
    # GET Q VALUES
    # -------------------------------
    def get_q(self, state):
        state = self.discretize(state)
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_size)
        return self.q_table[state]

    # -------------------------------
    # ACTION SELECTION
    # -------------------------------
    def act(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)

        q_values = self.get_q(state)
        return np.argmax(q_values)

    # -------------------------------
    # TRAINING STEP
    # -------------------------------
    def train(self, state, action, reward, next_state, done):
        q_values = self.get_q(state)
        next_q_values = self.get_q(next_state)

        target = reward
        if not done:
            target += self.gamma * np.max(next_q_values)

        # Q-learning update
        q_values[action] += self.alpha * (target - q_values[action])

        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    # -------------------------------
    # OPTIONAL: RESET EPSILON (for evaluation)
    # -------------------------------
    def set_eval_mode(self):
        self.epsilon = 0.0

    # -------------------------------
    # DEBUG: PRINT TABLE SIZE
    # -------------------------------
    def info(self):
        print(f"Q-table size: {len(self.q_table)} states")
        
    
    def save(self, path="q_table.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self.q_table, f)

    def load(self, path="q_table.pkl"):
        try:
            with open(path, "rb") as f:
                self.q_table = pickle.load(f)
            print("✅ Q-table loaded successfully")
        except:
            print("⚠️ No Q-table found, using empty table")