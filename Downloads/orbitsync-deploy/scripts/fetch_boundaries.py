"""Download Natural Earth country + state/province boundaries for the AOI selector.

    python scripts/fetch_boundaries.py

Needs internet. Result: data/boundaries/regions.json (the backend also does this automatically on first start).
If your network blocks GitHub, download these two files manually and pass them:
    python scripts/fetch_boundaries.py --countries path/to/ne_110m_admin_0_countries.geojson \
                                       --states path/to/ne_50m_admin_1_states_provinces.geojson
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from services import boundaries  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", help="local GeoJSON file instead of downloading")
    ap.add_argument("--states", help="local GeoJSON file instead of downloading")
    a = ap.parse_args()
    cu = [Path(a.countries).resolve().as_uri()] if a.countries else None
    su = [Path(a.states).resolve().as_uri()] if a.states else None
    n = boundaries.build(cu, su)
    print(f"done: {n} countries")


if __name__ == "__main__":
    main()
