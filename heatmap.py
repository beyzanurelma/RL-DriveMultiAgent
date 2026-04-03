import numpy as np
import matplotlib.pyplot as plt
from config import GRID_SIZE


def plot_q_heatmap(qtable_path):
    Q = np.load(qtable_path)

    # State-wise max Q-value
    max_q = np.max(Q, axis=1)

    heatmap = max_q.reshape(GRID_SIZE, GRID_SIZE)

    plt.figure(figsize=(6, 5))
    plt.imshow(heatmap, cmap="hot")
    plt.colorbar(label="Max Q-value")
    plt.title("State Value Heatmap")
    plt.xlabel("Y")
    plt.ylabel("X")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_q_heatmap("saved_models/qtable_agent0.npy")

