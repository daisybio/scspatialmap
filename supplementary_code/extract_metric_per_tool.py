"""For every dataset of the given ratios, collect one metric of one run for all
tools of a layer into
<outdir>/metric_per_tool/<dataset>-ratio=<ratio>-layer=<layer>-run=<run>_<metric>.csv
with columns: metric, run, index, value, tool

Usage:
    python extract_metric_per_tool.py \
        --input /nfs/data3/mopitas/scspatialmap/outdir/microfluidics \
        --ratios 0.1 0.5 --layer c --metric cros_c --run 0 \
        --outdir /nfs/data3/mopitas/scspatialmap/results_thesis/
"""
import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--ratios", nargs="+", required=True)
parser.add_argument("--layer", required=True)
parser.add_argument("--metric", required=True)
parser.add_argument("--run", type=float, required=True)
parser.add_argument("--outdir", required=True)
args = parser.parse_args()

dest = Path(args.outdir) / "metric_per_tool"
dest.mkdir(parents=True, exist_ok=True)

for ratio in args.ratios:
    dataset_dirs = sorted(Path(args.input).glob(f"ratio_{ratio}/benchmark/metrics/*/*"))
    if not dataset_dirs:
        print(f"No datasets found for ratio {ratio}")
    for d in dataset_dirs:
        dataset = d.name
        dfs = []
        for f in sorted(d.glob(f"{dataset}_*_{args.layer}_metrics.csv")):
            tool = f.name[len(dataset) + 1 : -len(f"_{args.layer}_metrics.csv")]
            df = pd.read_csv(f, usecols=["run", "index", "value", "metric"])
            df = df[(df["metric"] == args.metric) & (df["run"] == args.run)]
            if df.empty:
                print(f"No rows for metric={args.metric}, run={args.run} in {f}")
                continue
            df["tool"] = tool
            dfs.append(df[["metric", "run", "index", "value", "tool"]])
        if not dfs:
            continue
        target = dest / f"{dataset}-ratio={ratio}-layer={args.layer}-run={args.run:g}_{args.metric}.csv"
        pd.concat(dfs, ignore_index=True).to_csv(target, index=False)
        print(f"{len(dfs)} tools -> {target}")
