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


    def creat_output_dir(self, type: str, out: str, ext: str) -> str:
        return f"{self.prefix}_{type}_{out}.{ext}"

    def print(self) -> None:
        for attr in vars(self):
            print(f"{attr}: {getattr(self, attr)}")

def extract_tool_name(path: Path) -> int:
    # TODO try to solve with regex later
    return path.name.split("_")[1]


def plot_heatmap(heatmap_data: DataFrame, layer: str, value: str, args: Arguments) -> None:
    plt.figure(figsize=(6, 4))
    sns.heatmap(heatmap_data, annot=True, cmap='viridis', fmt=".3f")
    plt.title(f"{layer.capitalize()} {"raw" if value == 'value' else "normalized"} Heatmap")
    plt.xlabel("Tool")
    plt.ylabel("Metric")
    plt.tight_layout()
    plt.savefig(args.creat_output_dir(type=value, out="heatmap", ext="png"))

def plot_neighborhood_k(summary_k: DataFrame, metric_name: str, args: Arguments) -> None:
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
    plt.savefig(args.creat_output_dir(type=metric_name, out="plot", ext="png"))
    plt.close()

# ---------------------------------------- main ------------------------------------

args = Arguments()

data = {}

for layer in args.layers:
    for path in getattr(args, layer):
        df = pd.read_csv(path)
        df['tool'] = extract_tool_name(path)
        if layer in list(data.keys()):
            data[layer] = pd.concat([data[layer], df], axis=0)
        else:
            data[layer] = df

if 'cat' in data:
    df_cat = data['cat']

    df_no_k = df_cat[df_cat['k'].isna() | (df_cat['k'] == '')]
    if not df_no_k.empty:
        hm = df_no_k.groupby(['metric', 'tool'], as_index=False)['value'].mean()
        hm = hm.pivot(index='metric', columns='tool', values='value')
        hm.to_csv(args.creat_output_dir(type='cat', out="summary", ext="csv"))
        plot_heatmap(hm, 'cat', 'cat_value', args)

    df_k = df_cat[df_cat['k'].notna()].copy()
    if not df_k.empty:
        df_k['k'] = df_k['k'].astype(int)
        for nbr_metric in df_k['metric'].unique():
            summary_k = df_k[df_k['metric'] == nbr_metric]\
                .groupby(['k', 'tool'], as_index=False)['value'].mean()\
                .pivot(index='k', columns='tool', values='value')
            summary_k.to_csv(args.creat_output_dir(type=nbr_metric, out="summary", ext="csv"))
            plot_neighborhood_k(summary_k, nbr_metric, args)

flipable = {
 'con_c_euc',
 'con_c_rmse',
 'con_ct_rmse',
 'con_g_rmse',
 'con_s_euc',
 'con_s_rmse_c',
 'con_s_rmse_ct',
 'con_s_rmse_g',
 'con_c_corr',
 'con_ct_corr',
 'con_c_cert',
 'con_ct_cert',
 'con_c_agre',
 'con_ct_agre'
 }

continuous_layers = [l for l in args.layers if l != 'cat']


heatmap_data = {
    'norm_value':{},
    'value':{}
}

for layer in continuous_layers:
    tmp = data[layer].groupby(['metric', 'tool'], as_index=False)['value'].mean()
    tmp['norm_value'] = tmp.groupby(['metric'], as_index=False)['value'].transform(
        lambda x: (x - x.min()) / (x.max() - x.min())
    )

    mask = tmp['metric'].isin(flipable)
    tmp.loc[mask, 'norm_value'] = 1 -  tmp.loc[mask, 'norm_value']

    for value in list(heatmap_data.keys()):
        heatmap_data[value][layer] = tmp.pivot(index='metric', columns='tool', values=value)
        # heatmap_data[value][layer].to_csv(args.summary.format(value=value, layer=layer))
        # plot_heatmap(heatmap_data[value][layer], layer, value, args)

for value in list(heatmap_data.keys()):
    tmp = pd.DataFrame()
    for layer in continuous_layers:
        tmp = pd.concat([heatmap_data[value][layer], tmp])
    tmp = tmp.sort_values('metric')
    tmp.to_csv(args.creat_output_dir(type=value, out="summary", ext="csv"))
    plot_heatmap(tmp, 'all', value, args)


import glob
print("=== FILES SAVED ===")
for f in sorted(glob.glob("*.csv") + glob.glob("*.png")):
    print(f)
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
