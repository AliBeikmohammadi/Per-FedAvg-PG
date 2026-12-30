# Per-FedAvg-PG

[![python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2609.22833-b31b1b.svg)](https://arxiv.org/abs/2609.22833)

Personalized federated reinforcement learning with a meta-learned policy initialization.

Agents with different Markov decision processes train a shared policy initialization through a server. Every agent then
adapts it with one local policy-gradient step. The code compares

* **Per-FedAvg-PG, exact variant**: local steps on the meta-policy gradient, with three estimates of the policy Hessian
  (plain score-function, causal/DiCE, low-variance curvature/LVC),
* **Per-FedAvg-PG, first-order variant**: the same without the Hessian,
* **FedAvg-PG**: local steps on the ordinary policy gradient, followed by the same adaptation step,
* methods that train an individual policy for each agent: a mixture of a global and a private policy, a shared
  representation with local output layers, and local training.

The tasks are navigation on a grid with a tabular policy, and continuous navigation with a neural or a log-linear policy.
The agents can differ in the rewards, the transitions and the initial distributions.

## Installation

Python 3.10 or later, no GPU.

```bash
git clone https://github.com/AliBeikmohammadi/Per-FedAvg-PG
cd Per-FedAvg-PG
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # with Python 3.10 or 3.11: pip install numpy matplotlib
pip install ziglang                  # only if there is no C compiler (gcc or clang)
```

The simulation kernel `per_fedavg_pg/fastsim.c` is compiled automatically on first use.

## Example

Train a shared initialization for eight agents with different goals, and evaluate it after one adaptation step:

```python
from per_fedavg_pg import protocol
from per_fedavg_pg.populations import random_population

agents, unseen = random_population('reward', seed=0)
theta = protocol.final_policy(agents, 'exact', alpha=20.0, beta=0.3, tau=5, seed=0, trajectories=300)
before, after = protocol.adapted_returns(agents, theta, alpha=20.0)
print(f'average return {before.mean():.2f} before and {after.mean():.2f} after the adaptation step')
```

The other methods are `'lvc'` and `'plain'` (exact variant with other Hessian estimates), `'fo'` and `'fedavg'`.

## Experiments

```bash
python scripts/goal_family.py        # one experiment
python run_all.py --workers 8        # all experiments, tables and figures (about 12 hours on two CPU cores)
python scripts/make_tables.py        # tables from the files in results/
python scripts/make_figures.py       # figures from the files in results/
```

The folder `results/` contains the results of all experiments. Use `--out FOLDER` to write new results to another folder.

| Script in `scripts/` | Experiment | Time on two CPU cores |
|---|---|---|
| `goal_family.py` | fixed goals: adaptation step size, tuning and batch size | 40 min |
| `random_populations.py` | random rewards, transitions or initial distributions, all methods | 81 min |
| `scaling.py` | number of agents, batch size and adaptation step size | 290 min |
| `new_seeds.py` | two settings of `scaling.py` on additional seeds | 5 min |
| `learning_curves.py` | returns and meta-gradient norms during training | 1 min |
| `local_steps.py`, `server_step.py` | number of local steps per round, server step size | 5 min |
| `inner_bias.py` | bias caused by the sampled adaptation step | 7 min |
| `stationarity.py` | training without sampling noise | 4 min |
| `hessian_estimates.py` | bias and variance of the Hessian estimates | 3 min |
| `navigation.py mlp`, `navigation.py linear` | continuous navigation with a neural or a log-linear policy | 87 min |
| `large_batches.py mlp`, `large_batches.py linear` | continuous navigation with larger batches | 115 min |
| `curvature.py` | continuous navigation: batch size of the Hessian estimate | 50 min |
| `unseen_goals.py` | continuous navigation: adaptation to unseen goals | 7 min |

`new_seeds.py`, `learning_curves.py` and `hessian_estimates.py` use the step sizes that `scaling.py`, `goal_family.py` and
`random_populations.py` have selected, and read them from the result files.

In the comparisons, all methods use the same total number of local steps, the same number of trajectories per local step and
the same adaptation step. The step size and the number of local steps per round are tuned for every method on separate seeds
(`per_fedavg_pg/protocol.py`). All random numbers are seeded, and the results do not depend on the number of processes.

## Structure

```
per_fedavg_pg/   gridworld.py, neural.py     tasks and policies
                 populations.py              agents that differ in rewards, transitions and initial distributions
                 protocol.py, baselines.py   training and evaluation, other personalization methods
                 fastsim.c, fast.py          simulation kernel in C and its Python interface
scripts/         experiments, tables and figures
results/         results of the experiments (*.npz)
tables/, figures/   output of make_tables.py and make_figures.py
run_all.py       runs everything
```

## Citation

```bibtex
@article{beikmohammadi2026personalized,
  title   = {Personalized Federated Reinforcement Learning via Model-Agnostic Meta-Learning: Convergence of Exact and
             Hessian-Free Meta-Policy Gradients},
  author  = {Beikmohammadi, Ali and Khirirat, Sarit and Magn{\'u}sson, Sindri},
  journal = {arXiv preprint arXiv:2609.22833},
  year    = {2026}
}
```

## License

MIT, see [`LICENSE`](LICENSE).
