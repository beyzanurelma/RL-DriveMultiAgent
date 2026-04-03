import pygame
import numpy as np
from env import Environment
from config import GRID_SIZE

CELL_SIZE = 6
WINDOW_SIZE = GRID_SIZE * CELL_SIZE


def greedy_action(Q_row):
    return np.argmax(Q_row)

def draw_grid(screen, grid_size, cell_size, color=(220, 220, 220)):
    for x in range(0, grid_size * cell_size, cell_size):
        pygame.draw.line(screen, color, (x, 0), (x, grid_size * cell_size))
    for y in range(0, grid_size * cell_size, cell_size):
        pygame.draw.line(screen, color, (0, y), (grid_size * cell_size, y))


def visualize_trained(qtable_path):
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("Trained RL Agent Animation")

    font = pygame.font.SysFont(None, 18)
    clock = pygame.time.Clock()

    Q = np.load(qtable_path)
    env = Environment()

    goal_reached_agents = set()

    running = True
    step_limit = 500
    step_count = 0

    while running and step_limit > 0:
        screen.fill((255, 255, 255))
        draw_grid(screen, GRID_SIZE, CELL_SIZE)

        # -------------------------
        # Draw obstacles
        # -------------------------
        for (x, y) in env.obstacles:
            pygame.draw.rect(
                screen,
                (0, 0, 0),
                (y * CELL_SIZE, x * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            )

        # -------------------------
        # Draw goal
        # -------------------------
        gx, gy = env.goal
        pygame.draw.rect(
            screen,
            (0, 255, 0),
            (gy * CELL_SIZE, gx * CELL_SIZE, CELL_SIZE, CELL_SIZE)
        )

        # -------------------------
        # Move & draw agents
        # -------------------------
        for agent_id, pos in env.agent_positions.items():

            # If agent already reached goal → freeze
            if agent_id in goal_reached_agents:
                status = "ReachedGoal"

            else:
                state = env.state_to_index(pos)
                action = greedy_action(Q[state])
                _, _, _, _, _, status = env.step(agent_id, action)

            # Status-based color + goal freeze
            if status == "ReachedGoal":
                color = (0, 180, 0)     
                goal_reached_agents.add(agent_id)

            elif status == "Collision":
                color = (255, 0, 0)     

            else:
                color = (255, 105, 180)     

            x, y = env.agent_positions[agent_id]
            pygame.draw.rect(
                screen,
                color,
                (y * CELL_SIZE, x * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            )

        # -------------------------
        # Legend
        # -------------------------
        legend_y = 5
        legends = [
            ("Agent", (255, 105, 180)),
            ("Goal", (0, 255, 0)),
            ("Obstacle", (0, 0, 0)),
            ("Collision", (255, 0, 0))
        ]

        for text, col in legends:
            pygame.draw.rect(screen, col, (5, legend_y, 10, 10))
            label = font.render(text, True, (0, 0, 0))
            screen.blit(label, (20, legend_y - 2))
            legend_y += 15

        # -------------------------
        # Step counter
        # -------------------------
        step_text = font.render(f"Step: {step_count}", True, (0, 0, 0))
        screen.blit(step_text, (WINDOW_SIZE - 90, 5))

        pygame.display.update()
        clock.tick(60)

        step_limit -= 1
        step_count += 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

    pygame.quit()


if __name__ == "__main__":
    visualize_trained("saved_models/qtable_agent0.npy")




