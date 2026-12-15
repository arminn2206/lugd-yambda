"""Shared constants and paths.

Split constants are copied from the official Yambda benchmark code
(benchmarks/yambda/constants.py) so that our numbers stay comparable with the paper.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"            # downloaded flat/50m parquet files
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

EVENT_TYPES = ["listens", "likes", "dislikes", "unlikes", "undislikes"]

# --- official Yambda protocol (timestamps are in seconds) ---
HOUR = 60 * 60
DAY = 24 * HOUR
GAP_SIZE = HOUR // 2                 # 30-minute gap
VAL_SIZE = DAY                       # 1 validation day
TEST_SIZE = DAY                      # 1 test day
LAST_TIMESTAMP = 26_000_000
TEST_TIMESTAMP = LAST_TIMESTAMP - TEST_SIZE   # 25,913,600
LISTEN_THRESHOLD = 50                # Listen+ = played_ratio_pct >= 50
NUM_RANKED = 100                     # length of every recommendation list
KS = [10, 100]                       # cut-offs reported in the paper (Table 6)
