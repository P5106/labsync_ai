"""Run the whole offline pipeline:  python -m ml.run_pipeline [--force] [--from N]

  s1 aggregate   raw FIRMS CSV  -> platform cell-days      (skipped if output exists, unless --force / --from 1)
  s2 train       harmonizer models + validation metrics
  s3 build       harmonised cell-day table served by the API
  s4 risk        7-day early-warning model + latest outlook
"""
import argparse
import time

from ml import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-run every step, including the (slow) CSV aggregation")
    ap.add_argument("--from", dest="start", type=int, default=0, help="start at step N (1-4)")
    ap.add_argument("--fetch", action="store_true", help="step 0 first: download/refresh the FIRMS record through the API (needs FIRMS_MAP_KEY)")
    a = ap.parse_args()

    if a.fetch:
        print("===== [0] download FIRMS record =====", flush=True)
        from ml.s0_fetch_firms import main as fetch
        fetch([])
        a.start = a.start or 1
        a.force = True

    steps = [
        (1, "aggregate raw CSVs", "ml.s1_aggregate", lambda: a.force or a.start == 1 or not C.AGG_FILE.exists()),
        (2, "train harmonizer", "ml.s2_train_harmonizer", lambda: True),
        (3, "build harmonised table", "ml.s3_build_harmonized", lambda: True),
        (4, "train early-warning model", "ml.s4_train_risk", lambda: True),
    ]
    for n, title, mod, needed in steps:
        if n < a.start or not needed():
            print(f"[{n}] {title}: skipped (output exists)")
            continue
        print(f"\n===== [{n}] {title} =====", flush=True)
        t0 = time.time()
        __import__(mod, fromlist=["main"]).main()
        print(f"[{n}] done in {time.time() - t0:.0f}s", flush=True)
    print("\nPipeline complete. Start the API with:  python backend/app.py")


if __name__ == "__main__":
    main()
