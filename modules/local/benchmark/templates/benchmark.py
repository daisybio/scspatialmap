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

        self.layers ={
            "c",
            "s",
            "g",
            "ct"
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


# ---------------------------------------- main ------------------------------------

args = Arguments()

data = {}

for layer in args.layers:
    if getattr(args, layer) is None:
        continue
    for path in getattr(args, layer):
        df = pd.read_csv(path)
        df['tool'] = extract_tool_name(path)

        if layer in data:
            data[layer] = pd.concat([data[layer], df], axis=0)
        else:
            data[layer] = df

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
 'con_ct_agre',
 'cat_c_euc',
 'cat_c_spatial_cons'
}

all_df = pd.concat(data.values(), axis=0)

all_df['value'] = pd.to_numeric(all_df['value'], errors='coerce')

is_k_metric = all_df['metric'].str.contains(r'_\\d+\$')

df_k = all_df[is_k_metric].copy()
df_standard = all_df[~is_k_metric].copy()


if not df_k.empty:
    parsed = df_k['metric'].str.extract(r'^(.*)_(\\d+)\$')
    df_k['base_metric'] = parsed[0]
    df_k['k'] = parsed[1].astype(int)

    for nbr_metric in df_k['base_metric'].unique():
        summary_k = (df_k[df_k['base_metric'] == nbr_metric]
        .groupby(['k', 'tool'], as_index=False)['value'].mean()
        .pivot(index='k', columns='tool', values='value'))

        summary_k.to_csv(args.creat_output_dir(type=nbr_metric, out="summary", ext="csv"))

if not all_df.empty:
    tmp = all_df.groupby(['metric', 'tool'], as_index=False)['value'].mean()
    tmp['norm_value'] = tmp.groupby('metric')['value'].transform(
        lambda x: (x - x.min()) / (x.max() - x.min())
    )


    mask = tmp['metric'].isin(flipable)
    tmp.loc[mask, 'norm_value'] = 1 - tmp.loc[mask, 'norm_value']

    for value in ['value', 'norm_value']:
        hm = tmp.pivot(index='metric', columns='tool', values=value).sort_index()
        hm.to_csv(args.creat_output_dir(type=value, out="summary", ext="csv"))
        plot_heatmap(hm, 'all', value, args)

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
