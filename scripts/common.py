"""Options and helpers shared by the experiment scripts.

    python scripts/<experiment>.py [--workers N] [--out FOLDER]

Every script writes one file <experiment>.npz to the output folder (default: results/).
"""
import argparse
import itertools
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')                              # one thread per worker process
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np                                                              # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from per_fedavg_pg import protocol                                              # noqa: E402
from per_fedavg_pg.protocol import standard_error                               # noqa: E402

_parser = argparse.ArgumentParser(usage=__doc__.split('\n')[2].strip())
_parser.add_argument('selection', nargs='*', help='parts of the experiment, see the docstring of the script')
_parser.add_argument('--workers', type=int, default=None, help='number of worker processes (default: one per CPU core)')
_parser.add_argument('--out', type=Path, default=ROOT / 'results')
options = _parser.parse_args()


def parallel(function, jobs, chunksize=1):
    """{job: function(job)} computed by the worker processes. The number of workers does not change the results."""
    jobs = list(dict.fromkeys(jobs))
    with Pool(options.workers) as pool:
        return dict(zip(jobs, pool.map(function, jobs, chunksize)))


def select(score, *grids):
    """The combination of values from the grids with the highest score."""
    return max(itertools.product(*grids), key=lambda x: score(*x))


def result_file(name):
    options.out.mkdir(parents=True, exist_ok=True)
    return options.out / f'{name}.npz'


def save(name, config, **data):
    np.savez_compressed(result_file(name), config=json.dumps(config, sort_keys=True), **data)
    print(f'wrote {result_file(name)}')


def paired(x, reference):
    """Mean of the paired difference with its standard error, as text."""
    d = x - reference
    return f'{d.mean():+.2f}±{standard_error(d):.2f}'
