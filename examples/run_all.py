"""
Run every example in order and rebuild results/ (figures, metrics, movies).

    python examples/run_all.py            # all (about 30 min on a laptop)
    python examples/run_all.py 02 06 08   # selected examples, by number

06 and 08 reuse the models saved by 02.
"""

import glob
import os
import runpy
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main(selected):
    scripts = sorted(glob.glob(os.path.join(HERE, "[0-9][0-9]_*.py")))
    if selected:
        scripts = [s for s in scripts if os.path.basename(s)[:2] in selected]
    sys.path.insert(0, HERE)
    for path in scripts:
        name = os.path.basename(path)
        print(f"=== {name}", flush=True)
        t0 = time.perf_counter()
        runpy.run_path(path, run_name="__main__")
        print(f"=== {name}: {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
