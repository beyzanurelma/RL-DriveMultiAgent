import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def log_episode(filename, ep, agent_id, total_reward, status, eps):
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    if not os.path.exists(filename):
        with open(filename, "w") as f:
            f.write("Episode,Agent,TotalReward,Status,Epsilon\n")

    if status != "ReachedGoal":
        status = "Collision"

    with open(filename, "a") as f:
        f.write(f"{ep},{agent_id},{float(total_reward):.2f},{status},{float(eps):.5f}\n")


def plot_rewards(csv_file, save_path=None):
    df = pd.read_csv(csv_file)

    # Summary satırlarını çıkar
    df = df[df["Agent"] != -1]

    avg_rewards = df.groupby("Episode")["TotalReward"].mean()

    plt.figure(figsize=(8, 4))
    plt.plot(avg_rewards, label="Average Reward")
    plt.xlabel("Episode")
    plt.ylabel("Average Reward")
    plt.title("Average Reward per Episode")
    plt.grid(True)
    plt.legend()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


def plot_collision_goal_stats(csv_file, save_path=None):
    df = pd.read_csv(csv_file)
    df = df[df["Agent"] != -1]

    collision_counts = df[df["Status"] == "Collision"].groupby("Episode").size()
    goal_counts = df[df["Status"] == "ReachedGoal"].groupby("Episode").size()

    plt.figure(figsize=(8, 5))
    plt.plot(collision_counts.index, collision_counts.values, label="Collisions")
    plt.plot(goal_counts.index, goal_counts.values, label="Reached Goal")

    plt.xlabel("Episode")
    plt.ylabel("Count")
    plt.title("Collision vs Goal Reached per Episode")
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


if __name__ == "__main__":
    plot_rewards(
        "logs/training_log_multi.csv",
        save_path="logs/average_reward_curve.png"
    )

    plot_collision_goal_stats(
        "logs/training_log_multi.csv",
        save_path="logs/collision_goal_stats.png"
    )




