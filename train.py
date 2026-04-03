from env import Environment
from agent import QAgent
from config import EPISODES, NUM_AGENTS, MAX_STEPS_PER_AGENT
from utils import log_episode, set_seed
import os
import numpy as np
import random


def train():
    # Fix random seeds for reproducibility
    set_seed(42)

    # Create folders if not exist
    os.makedirs("logs", exist_ok=True)
    os.makedirs("saved_models", exist_ok=True)

    LOG_FILE = "logs/training_log_multi.csv"

    # Create empty CSV with header
    with open(LOG_FILE, "w") as f:
        f.write("Episode,Agent,TotalReward,Status,Epsilon\n")

    # Initialize environment and agents
    env = Environment()
    agents = {i: QAgent() for i in range(NUM_AGENTS)}

    for ep in range(EPISODES):
        env.reset()  # New episode → new map
        print(f"Starting Episode {ep}")

        episode_agent_rewards = []

        # shuffle agent order each episode
        order = list(range(NUM_AGENTS))
        random.shuffle(order)

        for agent_id in order:
            agent = agents[agent_id]
            total_reward = 0.0
            done = False
            steps = 0
            status = "None"

            while not done and steps < MAX_STEPS_PER_AGENT:
                pos = env.agent_positions[agent_id]
                state = env.state_to_index(pos)

                action = agent.choose_action(state)
                s, a, r, s_next, done, status = env.step(agent_id, action)

                agent.update(s, a, r, s_next)

                total_reward += r
                steps += 1

            # Decay epsilon once per agent
            agent.decay_epsilon()

            # Log per-agent line
            log_episode(LOG_FILE, ep, agent_id, total_reward, status, agent.epsilon)

            episode_agent_rewards.append(total_reward)

        # Episode-level summary
        ep_mean = float(np.mean(episode_agent_rewards))
        ep_std = float(np.std(episode_agent_rewards))
        print(f"Episode {ep} Completed. mean_reward={ep_mean:.2f}, std={ep_std:.2f}")

    # Save all Q-tables
    for agent_id in range(NUM_AGENTS):
        np.save(f"saved_models/qtable_agent{agent_id}.npy", agents[agent_id].Q)

    print("All Q-tables saved successfully.")


if __name__ == "__main__":
    train()


