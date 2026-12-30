"""Figures from the result files (no simulation).

    python scripts/make_figures.py [--results FOLDER] [--out FOLDER]

Every figure is written as PDF and PNG.
"""
import argparse
import json
import logging
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use('Agg')
logging.getLogger('fontTools').setLevel(logging.ERROR)
import matplotlib.pyplot as plt                                                 # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument('--results', type=Path, default=ROOT / 'results')
parser.add_argument('--out', type=Path, default=ROOT / 'figures')
options = parser.parse_args()

EXACT, FIRST, FEDAVG, INK, MUTED, GRID = '#0072B2', '#D98200', '#009E73', '#222222', '#606060', '#E4E4E4'
BLUES, OCHRES = ['#8FBCE0', '#3F87C5', '#0B3C73'], ['#F2C177', '#DE8F1F', '#8F5400']                        # light to dark
STYLE = {'exact': (EXACT, 'o', '-', 'exact'), 'lvc': (BLUES[2], 'D', '-', 'exact (LVC)'), 'fo': (FIRST, '^', '-', 'first-order'),
         'fedavg': (FEDAVG, 's', '-', 'FedAvg-PG')}
mpl.rcParams.update({
    'font.family': 'cmr10', 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True, 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.edgecolor': MUTED, 'axes.linewidth': 0.6, 'text.color': INK,
    'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
    'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.dpi': 300, 'legend.frameon': False,
    'legend.handlelength': 1.6, 'legend.borderaxespad': 0.1, 'legend.labelspacing': 0.25, 'axes.labelpad': 2.5})


def load(name):
    return np.load(options.results / f'{name}.npz')


def error(x):
    return np.std(x, axis=0, ddof=1) / np.sqrt(len(x))


def panel(ax, title, x, y):
    ax.set_title(title, loc='left', pad=4)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(axis='y', color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def log_axis(axis, ticks, labels=None):
    axis.set_ticks(ticks)
    axis.set_ticklabels(labels or [f'{t:g}' for t in ticks])
    axis.minorticks_off()


def save(fig, name):
    for suffix in ('pdf', 'png'):
        fig.savefig(options.out / f'{name}.{suffix}', metadata={'CreationDate': None} if suffix == 'pdf' else None)   # no date, so that the files are reproducible
    plt.close(fig)
    print(f'wrote {name}')


# ---------------------------------------------------------------------------------------------

def theory():
    """Bias of the estimate, training without sampling noise, local steps and server step size."""
    fig, ax = plt.subplots(1, 4, figsize=(6.5, 1.8))
    # (a) bias against the inner batch, at a trained policy
    r = load('inner_bias')
    m, mean = r['m'], r['X'].mean(3)                                            # training x alpha x batch x statistic
    relative = np.sqrt(np.maximum(mean[..., :2], 1e-12) / mean[..., 2:])[-1]
    panel(ax[0], '(a) Bias of the estimate', r'inner batch $m_{\mathrm{in}}$', 'relative bias')
    for j, c in ((1, OCHRES[0]), (0, FIRST)):
        ax[0].plot(m, relative[j, :, 1], color=c, marker='^', ms=3, mew=0, lw=1.3, label=rf"first-order, $\alpha={r['alpha'][j]:g}$")
    for j, c in ((1, BLUES[0]), (0, EXACT)):
        ax[0].plot(m, relative[j, :, 0], color=c, marker='o', ms=2.8, mew=0, lw=1.3, label=rf"exact, $\alpha={r['alpha'][j]:g}$")
    x, start = np.array([m[-4], m[-1]], float), 0.4 * relative[0, -4, 0]
    ax[0].plot(x, start * x[0] / x, color=MUTED, lw=0.9, ls=':')
    ax[0].text(x[0] * 1.5, start * 0.33, r'$m_{\mathrm{in}}^{-1}$', color=MUTED, fontsize=7, ha='right', va='center')
    ax[0].set_xscale('log'), ax[0].set_yscale('log'), ax[0].set_ylim(4e-5, 3)
    log_axis(ax[0].xaxis, [1, 10, 100]), ax[0].minorticks_off()
    ax[0].legend(loc='lower left', fontsize=6)
    # (b) training without sampling noise
    r = load('stationarity')
    panel(ax[1], '(b) No sampling noise', 'rounds', r'$\Vert\nabla F(\theta^k)\Vert$')
    rules, alphas = list(r['rules']), list(r['alpha'])
    for rule, colours, marker, name in (('fo', OCHRES, '^', 'first-order'), ('exact', BLUES, 'o', 'exact')):
        for a, c in zip([1.0, 2.0, 5.0], colours):
            y = np.median(r['X'][rules.index(rule), alphas.index(a)], 0)
            ax[1].plot(r['rounds'], y, color=c, lw=1.3, marker=marker, ms=2.6, mew=0, label=name if a == 2.0 else None)
            if rule == 'fo':
                ax[1].text(r['rounds'][-1] * 1.3, y[-1], rf'$\alpha={a:g}$', fontsize=6.5, va='center')
    ax[1].set_xscale('log'), ax[1].set_yscale('log'), ax[1].set_xlim(0.7, 1.6e5), ax[1].set_ylim(2.5e-4, 0.7)
    log_axis(ax[1].xaxis, [1, 100, 10000], ['1', '$10^2$', '$10^4$']), ax[1].minorticks_off()
    ax[1].legend(loc='lower left')
    # (c), (d) local steps and server step size
    for a, name, x, title, label in ((ax[2], 'local_steps', 'tau', '(c) Local steps', r'$\tau$ ($K\tau$ fixed)'), (ax[3], 'server_step', 'eta', '(d) Server step size', r'$\eta$ ($\eta\beta\tau$ fixed)')):
        r = load(name)
        panel(a, title, label, r'$\Vert\nabla F(\theta^k)\Vert^2$')
        for k, c, marker in zip([7, 4, 0], BLUES[::-1], ('o', 's', 'v')):
            y = r['X'][list(r['k']).index(k), :, :, 0]
            a.errorbar(r[x], y.mean(1), yerr=error(y.T), color=c, lw=1.3, marker=marker, ms=2.8, mew=0, elinewidth=0.8, label=f"$n'={k}$")
        a.set_xscale('log', base=2), a.set_yscale('log'), a.set_ylim(3e-6, 9e-2), a.minorticks_off()
    log_axis(ax[2].xaxis, [1, 4, 16, 64]), log_axis(ax[3].xaxis, [1, 2, 4, 8, 16])
    ax[2].legend(loc='center right', bbox_to_anchor=(1.0, 0.36))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.885, bottom=0.21, wspace=0.52)
    save(fig, 'fig_theory')


def against_tau(ax, taus, x, m, **options):
    """Mean and standard error against the number of local steps. x: tau x seed."""
    colour, marker, style, name = STYLE[m]
    ax.errorbar(taus, x.mean(1), yerr=error(x.T), color=colour, ls=style, lw=1.3, marker=marker, ms=2.8, mew=0, elinewidth=0.8, label=name, **options)
    ax.set_xscale('log'), log_axis(ax.xaxis, [1, 5, 20, 80])


def comparison():
    """Gain of the exact variant over FedAvg-PG with tuned step size and local steps."""
    r, goal = load('scaling'), load('goal_family')
    populations = {'reward': ('#7B3F9E', 'o', '-', 'reward'), 'transitions': ('#1C8CA8', 's', '-', 'transitions'), 'all': ('#E0457B', '^', '-', 'all three'),
                   'goals': ('#7A6A00', 'D', (0, (3, 1.2)), 'goal family')}
    present = lambda name, values: [v for v in values if f'{name}={v}/reward/exact/train/train' in r.files]
    n, batch, alpha = sorted([8, *present('agents', (4, 16, 32))]), [30, *present('batch', (90, 300))], present('alpha', (5, 10, 20, 50, 100, 200))

    def gain(name, value, base, f, criterion='train'):
        """Paired differences to FedAvg-PG for every seed. The base setting (n = 8, 30 trajectories, alpha = 20) is stored as alpha=20."""
        if f == 'goals':
            get = lambda m: goal[f'{m}/20/both'] if value == base else goal[f'batch={value}/{m}']
        else:
            setting = 'alpha=20' if value == base else f'{name}={value}'
            get = lambda m: r[f'{setting}/{f}/{m}/{criterion}/{criterion}']
        return (get('exact') - get('fedavg')).mean(1)

    fig, ax = plt.subplots(1, 4, figsize=(6.5, 2.05), sharey=True)
    for a, title, x, name, values, base, criterion, shown in (
            (ax[0], '(a) Training agents', 'number of agents $n$', 'agents', n, 8, 'train', ('reward', 'transitions', 'all')),
            (ax[1], '(b) Unseen agents', 'number of agents $n$', 'agents', n, 8, 'new', ('reward', 'transitions', 'all')),
            (ax[2], '(c) Batch size', r'trajectories $m_{\mathrm{tot}}$', 'batch', batch, 30, 'train', ('reward', 'transitions', 'all', 'goals')),
            (ax[3], '(d) Adaptation step size', r'$\alpha$', 'alpha', alpha, 20, 'train', ('reward', 'transitions', 'all'))):
        panel(a, title, x, 'exact minus FedAvg-PG' if a is ax[0] else '')
        a.axhline(0, color=INK, lw=0.7)
        for f in shown:
            colour, marker, style, text = populations[f]
            y = np.array([gain(name, v, base, f, criterion) for v in values if f != 'goals' or v == base or f'batch={v}/exact' in goal.files])
            a.errorbar(values[:len(y)], y.mean(1), yerr=error(y.T), color=colour, lw=1.3, ls=style, marker=marker, ms=3, mew=0, elinewidth=0.8, label=text)
        a.set_xscale('log'), log_axis(a.xaxis, values)
    handles, names = ax[2].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncols=4, bbox_to_anchor=(0.53, 0.0), columnspacing=2.0, handlelength=2.2)
    fig.subplots_adjust(left=0.078, right=0.995, top=0.895, bottom=0.275, wspace=0.09)
    save(fig, 'fig_comparison')


def local_steps():
    """Adapted return against the number of local steps per round, for every population and two adaptation step sizes."""
    goal, random = load('goal_family'), load('random_populations')
    taus = json.loads(str(random['config']))['taus']
    columns = {'goal family': None, 'reward': 'reward', 'transitions': 'transitions', 'all three': 'all'}
    fig, ax = plt.subplots(2, 4, figsize=(6.5, 2.9), sharex=True)
    for q, a in enumerate((5, 20)):
        for j, (title, f) in enumerate(columns.items()):
            panel(ax[q, j], (title if f is None else f'agents differ in: {title}') if q == 0 else '', r'local steps $\tau$' if q else '', rf'adapted return, $\alpha={a}$' if j == 0 else '')
            for m in ('fedavg', 'fo', 'exact'):
                against_tau(ax[q, j], taus, goal[f'{m}/{a}/by_tau'].mean(2) if f is None else random[f'{f}/{m}/{a}/by_tau'][:, :, 0], m)
    ax[1, 3].legend(loc='lower right')
    fig.subplots_adjust(left=0.065, right=0.99, top=0.925, bottom=0.135, wspace=0.24, hspace=0.18)
    save(fig, 'fig_local_steps')


def learning_curves():
    """Adapted return and squared meta-gradient norm during training (random populations)."""
    r = load('learning_curves')
    families = {'reward': 'reward', 'transitions': 'transitions', 'all': 'all three'}
    fig, ax = plt.subplots(2, 3, figsize=(6.5, 2.8), sharex=True)
    for j, (f, title) in enumerate(families.items()):
        for q, (row, label) in enumerate(((1, 'adapted return'), (2, r'$\Vert\nabla F(\theta^k)\Vert^2$'))):
            panel(ax[q, j], f'agents differ in: {title}' if q == 0 else '', r'local steps $k\tau$' if q else '', label if j == 0 else '')
            for m in ('fedavg', 'fo', 'exact'):
                colour, marker, style, name = STYLE[m]
                x, k = r[f'{f}/{m}/20'][:, :, row], r[f'{f}/{m}/20/rounds'] * r[f'{f}/{m}/20/tau']
                ax[q, j].plot(k, x.mean(0), color=colour, lw=1.4, ls=style, marker=marker, ms=2.6, mew=0, label=name)
                ax[q, j].fill_between(k, x.mean(0) - error(x), x.mean(0) + error(x), color=colour, alpha=0.18, lw=0)
        ax[1, j].set_yscale('log'), ax[1, j].minorticks_off(), ax[1, j].set_ylim(8e-3, 0.6)
    ax[0, 0].legend(loc='lower right')
    fig.subplots_adjust(left=0.075, right=0.99, top=0.925, bottom=0.14, wspace=0.22, hspace=0.18)
    save(fig, 'fig_learning_curves')


if __name__ == '__main__':
    options.out.mkdir(parents=True, exist_ok=True)
    for figure in (theory, comparison, local_steps, learning_curves):
        figure()
