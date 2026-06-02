#!/usr/bin/env python3

import os
os.environ["MPLCONFIGDIR"] = "./tmp/mpl"
os.environ["NUMBA_CACHE_DIR"] = "./tmp/numba"

# versions
import platform
import yaml

# arguments
from pathlib import Path
from pandas import DataFrame

# main
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ------------------------------------- functions ----------------------------------

class Arguments:
    """Parses the input arguments coming from nextflow"""

    def __init__(self) -> None:
        self.parse_input_args()
        self.creat_output_dirs()

    def parse_input_args(self) -> None:
        self.prefix = "$task.ext.prefix" if "$task.ext.prefix" != "null" else "$meta.id"

        self.c = "${cell}"
        self.s = "${spot}"
        self.g = "${gene}"
        self.ct = "${cell_type}"
        self.cat = "${cat_cell}"

        self.layers ={
            "c",
            "s",
            "g",
            "ct",
            "cat"
        }

        def _tranlate_to_python(input_str, value_str):
            if value_str.strip() == "":
                return None
            else:
                if input_str in self.layers:
                    paths = [Path(p.strip()) for p in value_str.strip('[] ').split(' ')]
                    for path in paths:
                        if not path.exists():
                            raise FileNotFoundError(f"Path does not exist: {path}")
                    return paths
                else:
                    return value_str.strip()

        for var in self.layers:
            raw_value = getattr(self, var)
            processed_value = _tranlate_to_python(var, raw_value)
            setattr(self, var, processed_value)

    def creat_output_dirs(self) -> None:
        outputs = {"summary": "csv", "heatmap": "png", "plot": "png"}

        for out, ext in outputs.items():
            for layer in self.layers:
                dir = f"{self.prefix}_{layer}_{out}.{ext}"
                setattr(self, f"{layer}_{out}", dir)

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

def extract_tool_name(path: Path) -> int:
    # TODO try to solve with regex later
    return path.name.split("_")[1]

def plot_heatmap(heatmap_data: DataFrame, layer: str, args: Arguments) -> None:
    plt.figure(figsize=(6, 4))
    sns.heatmap(heatmap_data, annot=True, cmap='viridis', fmt=".3f")
    plt.title(f"{layer.capitalize()} Heatmap")
    plt.xlabel("Tool")
    plt.ylabel("Metric")

    plt.tight_layout()
    plt.savefig(getattr(args, f"{layer}_heatmap"))
    plt.close()

def plot_neighborhood_k(summary_k: DataFrame, layer: str, metric_name: str, args: Arguments) -> None:
    """Generates a line plot tracking performance across multiple neighborhood sizes (K)"""
    plt.figure(figsize=(6, 4))

    for tool in summary_k.columns:
        plt.plot(summary_k.index, summary_k[tool], marker='o', label=tool)

    formatted_title = metric_name.replace('_', ' ').title()

    plt.title(formatted_title)
    plt.xlabel("Neighborhood Size (K)")
    plt.ylabel("Hit Number")
    plt.xticks(sorted(summary_k.index))
    leg = plt.legend()
    for handle in leg.legend_handles:
        handle.set_marker('None')
    plt.tight_layout()
    base_plot_path = getattr(args, f"{layer}_plot")
    output_plot_path = base_plot_path.replace(f"_{layer}_plot.png", f"_{metric_name}_plot.png")
    plt.savefig(output_plot_path)
    plt.close()

# ---------------------------------------- main ------------------------------------

args = Arguments()

dict = {}

for layer in args.layers:
    for path in getattr(args, layer):
        df = pd.read_csv(path)
        df['tool'] = extract_tool_name(path)
        print("test")
        print(df)
        if layer in list(dict.keys()):
            dict[layer] = pd.concat([dict[layer], df], axis=0)
        else:
            dict[layer] = df

for layer in args.layers:
    df_layer = dict[layer]


    if layer == 'cat':
        if 'k' in df_layer.columns:
            df_no_k = df_layer[df_layer['k'].isna()]
            if not df_no_k.empty:
                result_no_k = df_no_k.groupby(['metric', 'tool'], as_index=False)['value'].mean()
                heatmap_data = result_no_k.pivot(index='metric', columns='tool', values='value')

                heatmap_data.to_csv(getattr(args, f"{layer}_summary"))
                plot_heatmap(heatmap_data, layer, args)

        if 'k' in df_layer.columns:
            df_k_all = df_layer[df_layer['k'].notna()].copy()

            if not df_k_all.empty:
                df_k_all['k'] = df_k_all['k'].astype(int)

                for nbr_metric in df_k_all['metric'].unique():
                    df_m = df_k_all[df_k_all['metric'] == nbr_metric]

                    result_k = df_m.groupby(['k', 'tool'], as_index=False)['value'].mean()
                    summary_k = result_k.pivot(index='k', columns='tool', values='value')

                    base_csv_path = getattr(args, f"{layer}_summary")
                    output_csv_path = base_csv_path.replace(f"_{layer}_summary.csv", f"_{nbr_metric}_summary.csv")
                    summary_k.to_csv(output_csv_path)

                    plot_neighborhood_k(summary_k, layer, nbr_metric, args)
    else:
        result = df_layer.groupby(['metric', 'tool'], as_index=False)['value'].mean()
        heatmap_data = result.pivot(index='metric', columns='tool', values='value')
        heatmap_data.to_csv(getattr(args, f"{layer}_summary"))
        plot_heatmap(heatmap_data, layer, args)

# -------------------------------------- versions ----------------------------------

versions = {
    "${task.process}": {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "seaborn": sns.__version__,
        "matplotlib": plt.matplotlib.__version__
    }
}

with open("versions.yml", "w") as f:
    yaml.dump(versions, f)
