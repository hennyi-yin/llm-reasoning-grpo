"""Run round 35 sequentially; finished stages are skipped on restart."""
import argparse
import fcntl

from scripts.run_math_extension import run
from src.recipe_sft import WORK, stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stage0", "all"),
                        help="stage0: adapter scaling and self-generation only; all: also train and compare arms")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK.parent / "math_extension.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(WORK, stages(args.mode))


if __name__ == "__main__":
    main()
