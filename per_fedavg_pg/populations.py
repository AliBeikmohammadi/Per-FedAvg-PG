"""Populations of agents.

Tabular agents live on the 5 x 5 grid of `gridworld.py` and can differ in
  reward       the goal cell,
  transitions  a permutation of the four actions,
  start        the initial distribution: uniform over the two outer columns or rows of one side of the grid.
Continuous agents live in the navigation task of `neural.py` and can differ in the goal position and
in the heading, a rotation of the eight directions.
"""
import itertools

import numpy as np

from . import gridworld
from .fast import TabularPopulation, navigation_agent

CENTRE = 12                                                                     # cell in the middle of the grid
PERMUTATIONS = list(itertools.permutations(range(4)))
_DIRECTIONS = np.array([(0, -1), (0, 1), (-1, 0), (1, 0)])                      # up, down, left, right
_TURN, _FLIP = np.array([[0, -1], [1, 0]]), np.array([[-1, 0], [0, 1]])
SYMMETRIES = [np.linalg.matrix_power(_TURN, j) @ (_FLIP if flip else np.eye(2, dtype=int))
              for flip in (0, 1) for j in range(4)]                             # element 0 is the identity


def permutation(symmetry):
    """Permutation of the actions that sends every direction to its image under the symmetry."""
    return tuple(int(np.where((_DIRECTIONS == symmetry @ d).all(1))[0][0]) for d in _DIRECTIONS)


def grid_agent(goal=CENTRE, actions=(0, 1, 2, 3), half=None):
    mdp = gridworld.GridMDP(5, goal, 15, 0.9)
    mdp.nxt = mdp.nxt[:, list(actions)].copy()
    if half is not None:
        x, y = np.arange(25) % 5, np.arange(25) // 5
        mu = [x < 2, x > 2, y < 2, y > 2][half].astype(float)
        mu[goal] = 0.0
        mdp.mu = mu / mu.sum()
    return mdp


def goal_family():
    """Eight agents with goals in the four corners and at the four edge midpoints."""
    return TabularPopulation(gridworld.make_agents())


def permuted(k, n=8):
    """n agents with the goal in the centre. The actions of k agents are permuted by different symmetries."""
    return TabularPopulation([grid_agent(actions=permutation(SYMMETRIES[i if 1 <= i <= k else 0])) for i in range(n)])


FAMILIES = ['start', 'reward', 'transitions', 'all']                            # what differs between the agents


def random_population(family, seed, n=8, n_unseen=32):
    """Training agents and unseen agents, drawn independently from the same distribution."""
    rng = np.random.default_rng(10_000 + seed)

    def draw():
        goal = int(rng.integers(25)) if family in ('reward', 'all') else CENTRE
        actions = PERMUTATIONS[rng.integers(24)] if family in ('transitions', 'all') else (0, 1, 2, 3)
        half = int(rng.integers(4)) if family in ('start', 'all') else None
        return grid_agent(goal, actions, half)

    return TabularPopulation([draw() for _ in range(n)]), TabularPopulation([draw() for _ in range(n_unseen)])


def arc():
    """Continuous navigation: six training goals on an arc and three unseen goals between them."""
    angles = np.linspace(-0.5, 0.5, 6)
    between = ((angles[:-1] + angles[1:]) / 2)[[0, 2, 4]]
    agents = lambda a: [navigation_agent((0.8 * np.cos(x), 0.8 * np.sin(x))) for x in a]
    return agents(angles), agents(between)


def random_navigation(seed, n=8, n_unseen=8):
    """Continuous navigation: goals uniform on [-0.8, 0.8]^2 and headings uniform on [-pi, pi]."""
    rng = np.random.default_rng(50_000 + seed)
    draw = lambda: navigation_agent(rng.uniform(-0.8, 0.8, 2), heading=rng.uniform(-np.pi, np.pi))
    return [draw() for _ in range(n)], [draw() for _ in range(n_unseen)]
