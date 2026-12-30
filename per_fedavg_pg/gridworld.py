"""Tabular navigation.

Environment: W x W grid, four actions (up, down, left, right), moves off the grid leave the agent in
place, reward 1 in the goal cell at every time step t = 0, ..., H, discount gamma. Episodes start
uniformly in a cell other than the goal.

Policy: softmax over the actions in every state, theta in R^(S x A).
"""
import numpy as np


class GridMDP:
    def __init__(self, W, goal, H, gamma):
        self.S, self.A, self.H, self.gamma = W * W, 4, H, gamma
        self.nxt = np.zeros((self.S, 4), dtype=np.int64)
        for s in range(self.S):
            x, y = s % W, s // W
            for a, (nx, ny) in enumerate([(x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)]):
                self.nxt[s, a] = ny * W + nx if 0 <= nx < W and 0 <= ny < W else s
        self.r = np.zeros(self.S)
        self.r[goal] = 1.0
        mu = np.ones(self.S)
        mu[goal] = 0.0
        self.mu = mu / mu.sum()
        self.disc = gamma ** np.arange(H + 1)


def make_agents(W=5, H=15, gamma=0.9):
    """Eight agents with goals in the four corners and at the four edge midpoints."""
    c = W // 2
    cells = [(0, 0), (W - 1, 0), (0, W - 1), (W - 1, W - 1), (c, 0), (0, c), (W - 1, c), (c, W - 1)]
    return [GridMDP(W, y * W + x, H, gamma) for x, y in cells]
