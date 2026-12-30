"""Run all experiments, then make the tables and figures.

    python run_all.py [--workers N] [--out FOLDER]

The results go to the output folder (default: results/, whose files are overwritten). The tables and figures go to
tables/ and figures/, or into the output folder if another one is given. A run that was stopped continues with the
first unfinished experiment if the same command is given again.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# script and the parts of the experiment that run in one call
EXPERIMENTS = [('goal_family', 'alpha'), ('goal_family', 'batch=90'), ('goal_family', 'batch=300'), ('local_steps',), ('server_step',), ('inner_bias',),
               ('stationarity',), ('random_populations', 'reward'), ('random_populations', 'transitions'), ('random_populations', 'all'),
               ('random_populations', 'start'), ('scaling', *(f'alpha={a}' for a in (5, 10, 20, 50, 100, 200))), ('scaling', 'agents=4'),
               ('scaling', 'agents=16'), ('scaling', 'agents=32'), ('scaling', 'batch=90'), ('scaling', 'batch=300'), ('new_seeds',), ('learning_curves',),
               ('hessian_estimates',), ('unseen_goals',), ('navigation', 'mlp'), ('navigation', 'linear'), ('large_batches', 'mlp'),
               ('large_batches', 'linear'), ('curvature', '0', '10', '30', '100'), ('curvature', '300'), ('curvature', '1000')]


def python(script, *args):
    print(f"\n>>> {script} {' '.join(map(str, args))}", flush=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts' / script), *map(str, args)], check=True, cwd=ROOT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=None, help='number of worker processes (default: one per CPU core)')
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    options = parser.parse_args()
    out = options.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    workers = ['--workers', options.workers] if options.workers else []
    markers = []
    for name, *parts in EXPERIMENTS:
        markers.append(out / f"{'_'.join([name, *parts])}.done")                # marks a finished experiment
        if not markers[-1].exists():
            python(f'{name}.py', *parts, '--out', out, *workers)
            markers[-1].touch()
    target = ROOT if out == ROOT / 'results' else out
    python('make_tables.py', '--results', out, '--out', target / 'tables')
    python('make_figures.py', '--results', out, '--out', target / 'figures')
    for marker in markers:
        marker.unlink()
