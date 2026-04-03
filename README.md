# RL-Drive-MultiAgent

This project implements a multi-agent reinforcement learning system based on tabular Q-learning in a two-dimensional grid-world environment. Multiple autonomous agents learn individual navigation policies while interacting within a shared environment containing obstacles and a single goal cell.

---

## Project Structure

.
├── agent.py                 # Q-learning agent implementation
├── env.py                   # Grid-world environment definition
├── config.py                # Global configuration parameters
├── train.py                 # Training logic
├── main.py                  # Central entry point for the project
├── visualize.py             # Static environment visualization
├── visualize_trained.py     # Trained agent animation
├── heatmap.py               # Q-value heatmap visualization
├── utils.py                 # Utility functions (logging, plotting, seed control)
│
├── logs/                     # Training logs (CSV)
├── saved_models/             # Saved Q-tables
├── report.pdf                # Project report
└── README.md

---

## Requirements

- Python 3.9 or later
- Required Python libraries:
  - numpy
  - pygame
  - matplotlib

To install the dependencies, run:

pip install numpy pygame matplotlib

---

## How to Run

The entire project is controlled via a single entry-point script.

python main.py

After running the command, an interactive menu will be displayed:

1 - Train agents  
2 - Static environment visualization  
3 - Trained agents visualization  
4 - Reward plot  
5 - Q-table heatmap  
0 - Exit  

Select an option by entering the corresponding number.

---

## Training

- Multiple agents are trained using tabular Q-learning.
- Each agent maintains an independent Q-table.
- Agents interact within the same environment and compete for space.
- Training logs are saved in the logs/ directory.
- Trained Q-tables are saved in the saved_models/ directory.

---

## Visualization

The project includes multiple visualization tools:

- Static Visualization: Displays the environment layout with agents, obstacles, and the goal.
- Trained Visualization: Animates agent movements based on learned Q-values.
- Reward Plot: Shows reward progression during training.
- Q-value Heatmap: Visualizes the learned state-value distribution across the grid.

All visualization scripts are accessed through the main menu.

---

## Notes

- The virtual environment folder (.venv) is intentionally excluded from the submission.
- Random seeds are fixed to ensure reproducible results.
- All scripts are protected with __main__ guards to prevent unintended execution when imported.
