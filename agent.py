import numpy as np
from config import GRID_SIZE, ALPHA, GAMMA, EPSILON_START, EPSILON_MIN, EPSILON_DECAY

class QAgent:
    def __init__(self, Q=None):
        # Total number of states in the grid world
        self.state_size = GRID_SIZE * GRID_SIZE

        # Four possible actions: up, down, left, right
        self.action_size = 4

        # If no Q-table is provided, create a new one (for single-agent use)
        if Q is None:
            self.Q = np.zeros((self.state_size, self.action_size))
        else:
            # Shared table (critical improvement)
            self.Q = Q

        # Hyperparameters
        self.epsilon = EPSILON_START
        self.alpha = ALPHA
        self.gamma = GAMMA

    def choose_action(self, state):
        """Epsilon-greedy policy"""
        if np.random.rand() < self.epsilon:
            return np.random.randint(4)
        return np.argmax(self.Q[state])

    def update(self, s, a, r, s_next):
        """Classic Q-learning update"""
        td_target = r + self.gamma * np.max(self.Q[s_next])
        td_error = td_target - self.Q[s, a]
        self.Q[s, a] += self.alpha * td_error

    def decay_epsilon(self):
        """Epsilon decay"""
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)

