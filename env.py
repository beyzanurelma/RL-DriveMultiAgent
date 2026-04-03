import numpy as np
import random
from config import GRID_SIZE, NUM_OBSTACLES, REWARD_GOAL, REWARD_COLLISION, REWARD_STEP


class Environment:
    def __init__(self):
        self.grid_size = GRID_SIZE
        self.reset()

    def reset(self):
        """Creates a new random environment with:
        - obstacles
        - goal
        - agent start positions
        """
        self.obstacles = set()

        # Random obstacle placement
        while len(self.obstacles) < NUM_OBSTACLES:
            x = random.randint(0, self.grid_size - 1)
            y = random.randint(0, self.grid_size - 1)
            self.obstacles.add((x, y))

        # Random goal
        self.goal = (
            random.randint(0, self.grid_size - 1),
            random.randint(0, self.grid_size - 1)
        )

        # Agent initial positions
        self.agent_positions = {}
        for agent_id in range(50):
            while True:
                x = random.randint(0, self.grid_size - 1)
                y = random.randint(0, self.grid_size - 1)
                pos = (x, y)

                # Start position should not be obstacle or overlapping
                if pos not in self.obstacles and pos != self.goal and pos not in self.agent_positions.values():
                    self.agent_positions[agent_id] = pos
                    break

        return self.agent_positions

    def state_to_index(self, pos):
        """Converts (x, y) position to 1D index for Q-table."""
        return pos[0] * self.grid_size + pos[1]

    def move(self, pos, action):
        """Moves agent in the grid."""
        x, y = pos

        if action == 0:
            x -= 1
        elif action == 1:
            x += 1
        elif action == 2:
            y -= 1
        elif action == 3:
            y += 1

        # Stay inside the map
        x = max(0, min(self.grid_size - 1, x))
        y = max(0, min(self.grid_size - 1, y))

        return (x, y)

    def step(self, agent_id, action):
        """Executes environment step for one agent."""
        old_pos = self.agent_positions[agent_id]
        new_pos = self.move(old_pos, action)

        reward = REWARD_STEP
        done = False
        status = "Collision"

        if new_pos in self.obstacles:
            reward += REWARD_COLLISION
            done = True
            status = "Collision"

        for other_id, other_pos in self.agent_positions.items():
            if other_id != agent_id and other_pos == new_pos:
                reward += REWARD_COLLISION
                done = True
                status = "Collision"
                break

        if new_pos == self.goal:
           reward += REWARD_GOAL
           done = True
           status = "ReachedGoal"

        old_dist = abs(old_pos[0] - self.goal[0]) + abs(old_pos[1] - self.goal[1])
        new_dist = abs(new_pos[0] - self.goal[0]) + abs(new_pos[1] - self.goal[1])

        if new_dist < old_dist:
           reward += 1.0
        else:
           reward -= 0.5

        self.agent_positions[agent_id] = new_pos

        s = self.state_to_index(old_pos)
        s_next = self.state_to_index(new_pos)

        return s, action, reward, s_next, done, status


