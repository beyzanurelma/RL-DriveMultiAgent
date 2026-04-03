import pygame
from env import Environment
from config import GRID_SIZE

# Size of each cell in pixels
CELL_SIZE = 6

# Screen size
WINDOW_SIZE = GRID_SIZE * CELL_SIZE

def draw_grid(screen, grid_size, cell_size, color=(220, 220, 220)):
    for x in range(0, grid_size * cell_size, cell_size):
        pygame.draw.line(screen, color, (x, 0), (x, grid_size * cell_size))
    for y in range(0, grid_size * cell_size, cell_size):
        pygame.draw.line(screen, color, (0, y), (grid_size * cell_size, y))



def visualize():
    """
    Static visualization of the environment:
    - Obstacles (black)
    - Goal (green)
    - Agents (blue)
    - Agent on goal (dark green)
    """

    pygame.init()

    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("RL Multi-Agent Grid Visualization")

    env = Environment()

    font = pygame.font.SysFont(None, 18)

    running = True
    while running:

        screen.fill((255, 255, 255))
        draw_grid(screen, GRID_SIZE, CELL_SIZE)

        # -------------------------
        # Draw Obstacles (Black)
        # -------------------------
        for (x, y) in env.obstacles:
            pygame.draw.rect(
                screen,
                (0, 0, 0),
                (y * CELL_SIZE, x * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            )

        # -------------------------
        # Draw Goal (Green)
        # -------------------------
        gx, gy = env.goal
        pygame.draw.rect(
            screen,
            (0, 255, 0),
            (gy * CELL_SIZE, gx * CELL_SIZE, CELL_SIZE, CELL_SIZE)
        )

        # -------------------------
        # Draw Agents
        # -------------------------
        for (x, y) in env.agent_positions.values():

            # Default agent color
            color = (255, 105, 180)  

            # Agent reached goal
            if (x, y) == env.goal:
                color = (0, 180, 0)  

            pygame.draw.rect(
                screen,
                color,
                (y * CELL_SIZE, x * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            )

        # -------------------------
        # Draw Legend
        # -------------------------
        legend_y = 5
        legends = [
            ("Agent", (255, 105, 180)),
            ("Goal", (0, 255, 0)),
            ("Obstacle", (0, 0, 0))
        ]

        for text, col in legends:
            pygame.draw.rect(screen, col, (5, legend_y, 10, 10))
            label = font.render(text, True, (0, 0, 0))
            screen.blit(label, (20, legend_y - 2))
            legend_y += 15

        pygame.display.update()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

    pygame.quit()


if __name__ == "__main__":
    visualize()


