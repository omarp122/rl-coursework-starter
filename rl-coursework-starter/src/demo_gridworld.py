"""Demo training code, to show the pipeline working: tabular Q-learning or SARSA on the cliff-walking gridworld of
Sutton and Barto (2018), Example 6.6. Replace this file with your own training code, or with a thin wrapper around
the training code of the repository you build on, keeping the signature train(params, seed, log).

The grid has 4 rows and 12 columns. The agent starts in the bottom-left cell and the goal is the bottom-right cell.
The cells between them are a cliff: stepping into one gives a reward of -100 and sends the agent back to the start.
Every other step gives -1.
"""
import numpy as np

ROWS, COLS = 4, 12
START, GOAL = (3, 0), (3, 11)
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left


def step(state, action):
    row, col = state
    d_row, d_col = MOVES[action]
    row = min(max(row + d_row, 0), ROWS - 1)
    col = min(max(col + d_col, 0), COLS - 1)
    if row == ROWS - 1 and 0 < col < COLS - 1:  # the cliff
        return START, -100.0, False
    return (row, col), -1.0, (row, col) == GOAL


def greedy_return(q, max_steps=100):
    """Return of one episode following the greedy policy, stopped after max_steps steps."""
    state, total = START, 0.0
    for _ in range(max_steps):
        state, reward, done = step(state, int(np.argmax(q[state])))
        total += reward
        if done:
            break
    return total


def train(params, seed, log):
    rng = np.random.default_rng(seed)
    q = np.zeros((ROWS, COLS, len(MOVES)))
    alpha, gamma, epsilon = params["alpha"], params["gamma"], params["epsilon"]
    sarsa = params["algorithm"] == "sarsa"

    def choose(state):  # epsilon-greedy, ties broken at random
        if rng.random() < epsilon:
            return int(rng.integers(len(MOVES)))
        values = q[state]
        return int(rng.choice(np.flatnonzero(values == values.max())))

    env_steps = 0
    for episode in range(1, params["episodes"] + 1):
        state, action, total, done = START, choose(START), 0.0, False
        while not done:
            next_state, reward, done = step(state, action)
            next_action = choose(next_state)
            if done:
                target = reward
            elif sarsa:
                target = reward + gamma * q[next_state][next_action]
            else:
                target = reward + gamma * q[next_state].max()
            q[state][action] += alpha * (target - q[state][action])
            state, action = next_state, next_action
            total += reward
            env_steps += 1
        row = {"episode": episode, "env_steps": env_steps, "train_return": total}
        if episode % params["eval_every"] == 0:
            row["eval_return"] = greedy_return(q)
        log(**row)
