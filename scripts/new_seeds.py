"""Exact variant and FedAvg-PG on 20 additional seeds (tabular, exact evaluation).

The settings of scaling.py with 32 training agents and with 300 trajectories per local step. The step sizes and the
numbers of local steps per round are those that scaling.py selected. The script reads them from its result file.
"""
from common import ROOT, np, options, parallel, paired, protocol, save
from scaling import FAMILIES, SETTINGS, evaluate

protocol.SEEDS = range(1000, 1020)
NAMES, METHODS, CRITERIA = ['agents=32', 'batch=300'], ['fedavg', 'exact'], ['train', 'new']

if __name__ == '__main__':
    folder = options.out if (options.out / 'scaling.npz').exists() else ROOT / 'results'
    tuned, jobs = np.load(folder / 'scaling.npz'), {}
    for x in NAMES:
        for f in FAMILIES:
            for m in METHODS:
                for c in CRITERIA:
                    beta, tau = tuned[f'{x}/{f}/{m}/{c}/setting']
                    jobs[(x, f, m, c)] = (f, m, SETTINGS[x]['alpha'], SETTINGS[x]['agents'], SETTINGS[x]['batch'], float(beta), int(tau))
    E = parallel(evaluate, jobs.values())
    data = {f'{x}/{f}/{m}/{c}': E[job][c] for (x, f, m, c), job in jobs.items()}                                    # seed x agent
    data.update({f'{x}/{f}/optimum': E[jobs[(x, f, 'fedavg', 'train')]]['optimum'] for x in NAMES for f in FAMILIES})
    save('new_seeds', dict(seeds=[protocol.SEEDS.start, protocol.SEEDS.stop], settings=NAMES), **data)
    for x in NAMES:
        for f in FAMILIES:
            get, fails = lambda m, c: data[f'{x}/{f}/{m}/{c}'].mean(1), lambda m: (data[f'{x}/{f}/{m}/train'] < 0.1 * data[f'{x}/{f}/optimum']).mean()
            print(f'{x:9s} {f:11s} training agents {paired(get("exact", "train"), get("fedavg", "train"))}, unseen agents {paired(get("exact", "new"), get("fedavg", "new"))},',
                  f'agents that fail {fails("fedavg"):.0%} and {fails("exact"):.0%}')
