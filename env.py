import numpy as np
import random

class WSNEnv:
    def __init__(self, num_nodes=5, max_energy=100):
        self.num_nodes = num_nodes
        self.max_energy = max_energy

        # Energy model constants
        self.base_energy = 0.5
        self.alpha = 0.05  # distance impact

        # Packet system
        self.max_queue = 10
        self.packet_arrival_prob = 0.5

        # Transmission reliability
        self.packet_loss_prob = 0.1

        self.reset()

    # -------------------------------
    # RESET ENVIRONMENT
    # -------------------------------
    def reset(self):
        # Each node starts with full energy
        self.energy = np.full(self.num_nodes, self.max_energy, dtype=float)

        # Random initial packet queues
        self.queues = np.random.randint(1, 5, size=self.num_nodes)

        # Random distances (simulate topology)
        self.distances = np.random.uniform(1, 10, size=self.num_nodes)

        self.steps = 0

        return self._get_state()

    # -------------------------------
    # STATE REPRESENTATION
    # -------------------------------
    def _get_state(self):
        # Normalize everything (VERY IMPORTANT for DQN)
        energy_norm = self.energy / self.max_energy
        queue_norm = self.queues / self.max_queue
        distance_norm = self.distances / 10

        return np.concatenate([energy_norm, queue_norm, distance_norm])

    # -------------------------------
    # STEP FUNCTION
    # -------------------------------
    def step(self, action):
        reward = 0
        done = False

        # ❌ Invalid action (dead node)
        if self.energy[action] <= 0:
            return self._get_state(), -20, True

        # -------------------------------
        # ENERGY CONSUMPTION MODEL
        # -------------------------------
        distance = self.distances[action]

        energy_used = self.base_energy + self.alpha * (distance ** 2)

        self.energy[action] -= energy_used

        # -------------------------------
        # PACKET TRANSMISSION
        # -------------------------------
        if self.queues[action] > 0:
            if random.random() > self.packet_loss_prob:
                # Successful transmission
                self.queues[action] -= 1
                reward += 5
            else:
                # Packet lost
                reward -= 2
        else:
            # Wasted transmission
            reward -= 1

        # -------------------------------
        # NEW PACKET ARRIVALS (DYNAMIC TRAFFIC)
        # -------------------------------
        for i in range(self.num_nodes):
            if random.random() < self.packet_arrival_prob:
                self.queues[i] = min(self.queues[i] + 1, self.max_queue)

        # -------------------------------
        # PENALTIES (IMPORTANT FOR LEARNING)
        # -------------------------------

        # Energy penalty
        reward -= energy_used * 0.3

        # Energy imbalance penalty
        imbalance = np.std(self.energy)
        reward -= imbalance * 0.2

        # Encourage using nodes with higher energy
        reward += (self.energy[action] / self.max_energy) * 1.0

        # -------------------------------
        # TERMINATION CONDITION
        # -------------------------------
        self.steps += 1

        if np.any(self.energy <= 0):
            done = True

        # Optional: max steps cap
        if self.steps >= 500:
            done = True

        return self._get_state(), reward, done

    # -------------------------------
    # OPTIONAL: RENDER FUNCTION (for debugging)
    # -------------------------------
    def render(self):
        print("\n--- Network State ---")
        for i in range(self.num_nodes):
            print(
                f"Node {i}: Energy={self.energy[i]:.2f}, "
                f"Queue={self.queues[i]}, "
                f"Distance={self.distances[i]:.2f}"
            )