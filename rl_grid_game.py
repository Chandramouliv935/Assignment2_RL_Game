import numpy as np
import random

# Grid size
grid_size = 4

# Actions: up, down, left, right
actions = ['up', 'down', 'left', 'right']

# Q-table
Q = np.zeros((grid_size, grid_size, len(actions)))

# Rewards
goal = (3, 3)
trap = (1, 1)

alpha = 0.1      # learning rate
gamma = 0.9      # discount factor
epsilon = 0.2    # exploration

def get_next_state(state, action):
    x, y = state

    if action == 'up': x = max(x - 1, 0)
    elif action == 'down': x = min(x + 1, grid_size - 1)
    elif action == 'left': y = max(y - 1, 0)
    elif action == 'right': y = min(y + 1, grid_size - 1)

    return (x, y)

def get_reward(state):
    if state == goal:
        return 10
    elif state == trap:
        return -10
    else:
        return -1

# Training
episodes = 500

for _ in range(episodes):
    state = (0, 0)

    while state != goal:
        x, y = state

        # Epsilon-greedy
        if random.uniform(0,1) < epsilon:
            action_idx = random.randint(0, 3)
        else:
            action_idx = np.argmax(Q[x, y])

        action = actions[action_idx]
        next_state = get_next_state(state, action)
        reward = get_reward(next_state)

        nx, ny = next_state

        # Q-learning update
        Q[x, y, action_idx] += alpha * (
            reward + gamma * np.max(Q[nx, ny]) - Q[x, y, action_idx]
        )

        state = next_state

# Display learned policy
print("\nOptimal Policy:")
for i in range(grid_size):
    for j in range(grid_size):
        best_action = actions[np.argmax(Q[i, j])]
        print(f"({i},{j}): {best_action}", end=" | ")
    print()
