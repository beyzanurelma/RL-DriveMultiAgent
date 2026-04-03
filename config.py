# Configuration file for global constants used throughout the project

# Size of the grid world (100x100)
GRID_SIZE = 100

# Number of agents learning simultaneously
NUM_AGENTS = 50

# Q-learning hyperparameters
ALPHA = 0.1          # Learning rate
GAMMA = 0.95         # Discount factor

# Exploration parameters for epsilon-greedy strategy
EPSILON_START = 1.0
EPSILON_DECAY = 0.995
EPSILON_MIN = 0.05

# Number of training episodes
EPISODES = 300

# Reward values
REWARD_GOAL = +100        # Reward for reaching the target
REWARD_COLLISION = -10   # Penalty for hitting obstacles or agents
REWARD_STEP = -1         # Small penalty for each step

# Number of obstacles randomly placed in the environment
NUM_OBSTACLES = 200
#A maximum step limit per agent was introduced to prevent infinite episodes and stabilize learning.
MAX_STEPS_PER_AGENT = 200
