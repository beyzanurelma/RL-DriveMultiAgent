from train import train
from visualize import visualize
from visualize_trained import visualize_trained
from heatmap import plot_q_heatmap
from utils import plot_rewards


def main():
    while True:
        print("\n=== RL Multi-Agent Project ===")
        print("1 - Train agents")
        print("2 - Static environment visualization")
        print("3 - Trained agents visualization")
        print("4 - Reward plot")
        print("5 - Q-table heatmap")
        print("0 - Exit")

        choice = input("Select option: ")

        if choice == "1":
            train()

        elif choice == "2":
            visualize()

        elif choice == "3":
            visualize_trained("saved_models/qtable_agent0.npy")

        elif choice == "4":
            plot_rewards("logs/training_log_multi.csv")

        elif choice == "5":
            plot_q_heatmap("saved_models/qtable_agent0.npy")

        elif choice == "0":
            print("Exiting...")
            break

        else:
            print("Invalid option!")


if __name__ == "__main__":
    main()

