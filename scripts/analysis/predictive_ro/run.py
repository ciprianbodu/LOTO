"""Run with python -m scripts.analysis.predictive_ro.run from the project."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic

from .experiment import GAMES, CONTROLS, CANDIDATES, prepare, evaluate


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, default=Path("_TESTE/Benchmark_33_metode_2026-12-24/Detalii.zip"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    t = monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        for f in as_completed([executor.submit(prepare, g, Path.cwd(), args.archive, args.out) for g in GAMES]):
            print(f.result(), round(monotonic()-t, 2), flush=True)
        for f in as_completed([executor.submit(evaluate, g, method, args.out)
                               for g in GAMES for method in CANDIDATES + CONTROLS]):
            print(f.result(), round(monotonic()-t, 2), flush=True)


if __name__ == "__main__":
    run()
