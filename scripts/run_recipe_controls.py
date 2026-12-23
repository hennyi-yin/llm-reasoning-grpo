"""Run round 36 sequentially; finished stages are skipped on restart."""
import fcntl

from scripts.run_math_extension import run
from src.recipe_controls import WORK, stages


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK.parent / "math_extension.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(WORK, stages())


if __name__ == "__main__":
    main()
