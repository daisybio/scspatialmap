"""Copy <dataset>_norm_value_summary.csv files for the given ratios into
<outdir>/norm_value_summaries/<dataset>-ratio=<ratio>_norm_value_summary.csv

Usage:
    python extract_norm_value_summaries.py \
        --input /nfs/data3/mopitas/scspatialmap/outdir/microfluidics \
        --ratios 0.1 0.5 \
        --outdir /nfs/data3/mopitas/scspatialmap/results_thesis/
"""
import argparse
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--ratios", nargs="+", required=True)
parser.add_argument("--outdir", required=True)
args = parser.parse_args()

dest = Path(args.outdir) / "norm_value_summaries"
dest.mkdir(parents=True, exist_ok=True)

for ratio in args.ratios:
    files = sorted(Path(args.input).glob(f"ratio_{ratio}/benchmark/summary/*/*_norm_value_summary.csv"))
    if not files:
        print(f"No files found for ratio {ratio}")
    for f in files:
        dataset = f.parent.name
        target = dest / f"{dataset}-ratio={ratio}_norm_value_summary.csv"
        shutil.copy(f, target)
        print(f"{f} -> {target}")
