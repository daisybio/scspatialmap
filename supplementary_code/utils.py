import re
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge

import scanpy as sc


# ===========================================================================
# Resources  (Nextflow execution trace)
# ===========================================================================

# process token (lower-cased, first word of the last ":"-separated name part)
# -> tool name as used in the *_summary.csv column headers
TOOL_TRACE2SUMMARY: Dict[str, str] = {
    "cytospace": "cytospace",            # the CYTOSPACE assignment step only
    "polyomino": "polyomino",
    "stem": "stem",
    "tangram": "tangram",
    "tangram2": "tangram2",
    "tangram_refined": "tangram+",
    "random_spot": "random-spot",
    "ground_truth_spot": "gt-spot",
}

RESOURCE_COLUMNS = ["Duration", "CPUs", "Peak memory", "Disk read", "Disk write"]


def _parse_size(x: str) -> float:
    num, unit = x.split()
    return float(num) * {
        "B": 1.0,
        "KB": 1e3,
        "MB": 1e6,
        "GB": 1e9,
        "TB": 1e12,
    }[unit]


def prepare_resources(
    df: pd.DataFrame,
    meta_id: str,
    tools: List[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Normalised resource-usage table (+ annotation table) for one dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Raw Nextflow execution trace (``pd.read_csv(path, sep="\\t")``).
    meta_id : str
        Dataset id / prefix (``brainatac``, ``tonsil``, ``embryo`` ...). The
        trace is filtered to this dataset only.
    tools : list, optional
        Process tokens (lower-case) to keep. Defaults to the keys of
        :data:`TOOL_TRACE2SUMMARY`. Only the *first* listed run of each tool is
        used (matching the original guo25 behaviour); for cytospace this is the
        ``CYTOSPACE`` assignment process, not ``CYTOSPACE_PRE`` / ``_POST``.

    Returns
    -------
    heatmap_data : pd.DataFrame
        tools x {Duration, CPUs, Peak memory, Disk read, Disk write}, min-max
        normalised so that ``1`` = best (least resource use).
    annot : pd.DataFrame
        Same shape, human readable strings for overlaying on the heatmap.
    """
    if tools is None:
        tools = list(TOOL_TRACE2SUMMARY)

    df = df.copy()
    last = df["name"].str.split(":").str[-1]
    df["tool"] = last.str.split().str[0].str.lower()
    df["meta_id"] = last.str.split().str[1].str.strip("()")

    df = df[df["meta_id"] == meta_id]
    df = df[df["tool"].isin(tools)]
    df = df.groupby("tool", sort=False).first()

    # numeric conversions -----------------------------------------------------
    df["duration_sec"] = pd.to_timedelta(df["duration"]).dt.total_seconds()
    df["cpu_pct"] = df["%cpu"].str.rstrip("%").astype(float)
    for col in ["peak_rss", "peak_vmem", "rchar", "wchar"]:
        df[col + "_bytes"] = df[col].apply(_parse_size)

    raw = pd.DataFrame(
        {
            "Duration": df["duration_sec"],
            "CPUs": df["cpu_pct"],
            "Peak memory": df["peak_rss_bytes"],
            "Disk read": df["rchar_bytes"],
            "Disk write": df["wchar_bytes"],
        }
    )

    # normalise: 1 - min-max  ->  higher == better (less resource use)
    heatmap_data = 1 - (raw - raw.min()) / (raw.max() - raw.min())

    # annotation strings ----------------------------------------------------
    def fmt_duration(sec):
        if sec < 60:
            return f"{int(round(sec))} s"
        mins = int(sec // 60)
        if sec % 60 >= 30:
            mins += 1
        return f"{mins} min"

    def fmt_size(n):
        for suffix, factor in [("T", 1e12), ("G", 1e9), ("M", 1e6), ("K", 1e3)]:
            if n >= factor:
                return f"{round(n / factor)}{suffix}"
        return str(round(n))

    annot = pd.DataFrame(
        {
            "Duration": df["duration_sec"].apply(fmt_duration),
            "CPUs": df["cpu_pct"].apply(lambda c: f"{c / 100:.1f}"),
            "Peak memory": df["peak_rss_bytes"].apply(fmt_size),
            "Disk read": df["rchar_bytes"].apply(fmt_size),
            "Disk write": df["wchar_bytes"].apply(fmt_size),
        }
    )

    rename = lambda t: TOOL_TRACE2SUMMARY.get(t, t)
    heatmap_data.index = heatmap_data.index.map(rename)
    annot.index = annot.index.map(rename)

    return heatmap_data, annot


# ===========================================================================
# Benchmark summaries  (ratios x datasets)
# ===========================================================================

def load_ratio_summaries(
    benchmark_dir: str,
    datasets: List[str],
    ratios: List[str] = None,
    kind: str = "norm_value",
) -> Tuple[Dict[Tuple[str, str], pd.DataFrame], List[str]]:
    """Load every ``<ds>_<kind>_summary.csv`` for the requested ratios/datasets.

    Returns
    -------
    frames : dict
        ``(ratio, dataset) -> DataFrame`` with **tools as rows** and metrics as
        columns (the transpose of the on-disk CSV). The ``-max`` suffix is
        stripped from the tool names.
    ratios : list
        The ratios that were loaded (auto-detected from
        ``benchmark_ratio*`` folders when not given).
    """
    benchmark_dir = Path(benchmark_dir)

    if ratios is None:
        ratios = sorted(
            p.name.replace("benchmark_ratio", "")
            for p in benchmark_dir.glob("benchmark_ratio*")
            if p.is_dir()
        )

    frames: Dict[Tuple[str, str], pd.DataFrame] = {}
    for ratio in ratios:
        for ds in datasets:
            path = (
                benchmark_dir
                / f"benchmark_ratio{ratio}"
                / "summary"
                / ds
                / f"{ds}_{kind}_summary.csv"
            )
            d = pd.read_csv(path, index_col="metric")
            d.columns = [c[:-4] if c.endswith("-max") else c for c in d.columns]
            frames[(ratio, ds)] = d.T

    return frames, ratios


def mean_over_ratios_datasets(
    frames: Dict[Tuple[str, str], pd.DataFrame]
) -> pd.DataFrame:
    """Mean of every metric across all (ratio, dataset) frames -> tools x metrics."""
    cube = pd.concat(
        frames.values(),
        keys=list(frames.keys()),
        names=["ratio", "dataset", "tool"],
    )
    return cube.groupby(level="tool", sort=False).mean()


def mean_over_datasets(
    frames: Dict[Tuple[str, str], pd.DataFrame], ratio: str, datasets: List[str]
) -> pd.DataFrame:
    """Mean of every metric across datasets, for a single ratio -> tools x metrics."""
    stacked = pd.concat([frames[(ratio, ds)] for ds in datasets])
    return stacked.groupby(level=0, sort=False).mean()


# ===========================================================================
# Metric taxonomy
# ===========================================================================

_RR_PREFIXES = ("cons", "agre", "cert")

_FAMILY_NAME = {
    "rmse": "RMSE",
    "mae": "MAE",
    "euc-spot": "Euclidean",
    "hits": "Hits",
    "corr": "Correctness",
    "ssim": "SSIM",
    "cosi": "Cosine",
    "cons": "Consistency",
    "agre": "Agreement",
    "cert": "Certainty",
    "rmse-rr": "RMSE",
    "mae-rr": "MAE",
}

_MATRIX_LEVEL2 = {"c": "M", "g": "GE", "ct": "CT"}


def strip_weighted(metric: str) -> Tuple[str, bool]:
    """``('rmse_c_w')`` -> ``('rmse_c', True)``."""
    if metric.endswith("_w"):
        return metric[:-2], True
    return metric, False


def is_spotwise(metric: str) -> bool:
    base, _ = strip_weighted(metric)
    return base.endswith("_s")


def is_repeated_run(metric: str) -> bool:
    base, _ = strip_weighted(metric)
    return base.startswith(_RR_PREFIXES) or "-rr_" in base


def metric_matrix(metric: str) -> str:
    """Which ground-truth matrix a metric belongs to: ``c`` / ``g`` / ``ct``."""
    base, _ = strip_weighted(metric)
    if re.search(r"(^|[_-])ct(_s)?$", base):
        return "ct"
    if re.search(r"(^|[_-])g(_s)?$", base):
        return "g"
    return "c"


def metric_family(metric: str) -> str:
    base, _ = strip_weighted(metric)
    base = re.sub(r"_s$", "", base)              # drop the spot-wise marker
    base = re.sub(r"[_-](c|g|ct)$", "", base)    # drop the matrix token
    return base


def metric_group(metric: str) -> str:
    """Column-group id: ``gt_c`` / ``gt_g`` / ``gt_ct`` / ``rr_c`` / ``rr_g`` / ``rr_ct``."""
    prefix = "rr" if is_repeated_run(metric) else "gt"
    return f"{prefix}_{metric_matrix(metric)}"


def metric_label(metric: str) -> str:
    """Human readable label. Weighted variants get a trailing ``(W)``."""
    base, weighted = strip_weighted(metric)
    fam = metric_family(metric)
    name = _FAMILY_NAME.get(fam, fam)

    markers = []
    if is_spotwise(metric):
        markers.append("S")
    if weighted:
        markers.append("W")
    if markers:
        name = f"{name} ({','.join(markers)})"
    return name


def metric_sort_key(metric: str):
    """Order within a group: family, spot-wise after aggregate, weighted right
    after its unweighted twin."""
    base, weighted = strip_weighted(metric)
    return (metric_family(metric), is_spotwise(metric), base, weighted)


def order_metrics(metrics: List[str]) -> List[str]:
    return sorted(metrics, key=metric_sort_key)


# ===========================================================================
# Assemble the funkyheatmap input
# ===========================================================================

TOOL_DISPLAY = {
    "cytospace": "CytoSpace",
    "polyomino": "Polyomino",
    "stem": "STEM",
    "tangram": "Tangram",
    "tangram2": "Tangram2",
    "tangram+": "Tangram+",
    "gt-spot": "Ground Truth",
    "random-spot": "Random",
}

GROUP2PALETTE = {
    "overall": "palette0",
    "Categories": "palette1",
    "datasets": "palette5",
    "gt_c": "palette2",
    "gt_g": "palette2",
    "gt_ct": "palette2",
    "rr_c": "palette3",
    "rr_g": "palette3",
    "rr_ct": "palette3",
    "Resources": "palette4",
}

GROUP2LEVEL1 = {
    "overall": "",
    "Categories": "Categories",
    "datasets": "Dataset",
    "gt_c": "Ground Truth",
    "gt_g": "Ground Truth",
    "gt_ct": "Ground Truth",
    "rr_c": "Repeated Runs",
    "rr_g": "Repeated Runs",
    "rr_ct": "Repeated Runs",
    "Resources": "Resources",
}

GROUP2LEVEL2 = {
    "overall": "",
    "Categories": "",
    "datasets": "",
    "gt_c": "M",
    "gt_g": "GE",
    "gt_ct": "CT",
    "rr_c": "M",
    "rr_g": "GE",
    "rr_ct": "CT",
    "Resources": "",
}

# left-to-right column-group order
GROUP_ORDER = [
    "overall",
    "Categories",
    "datasets",
    "gt_c", "gt_g", "gt_ct",
    "rr_c", "rr_g", "rr_ct",
    "Resources",
]

PALETTES = {
    "palette0": "Reds",
    "palette1": "Greys",
    "palette2": "Blues",
    "palette3": "Greens",
    "palette4": ["#fffbe6", "#fff5ba", "#ffee8e", "#ffdf62",
                 "#ffcf38", "#ffbc13", "#fda900", "#f89600"][::-1],
    # funkyheatmappy only recognises a handful of named palettes
    # (Blues/Reds/YlOrBr/Greens/Greys) -- anything else must be a plain hex
    # list, so "purple" is spelled out (ColorBrewer "Purples", light -> dark).
    "palette5": ["#fcfbfd", "#efedf5", "#dadaeb", "#bcbddc", "#9e9ac8",
                 "#807dba", "#6a51a3", "#54278f", "#3f007d"],
}


def build_benchmark(
    frames: Dict[Tuple[str, str], pd.DataFrame],
    ratios: List[str],
    datasets: List[str],
    resources: pd.DataFrame,
    score_weights: Dict[str, float] = None,
    annot: pd.DataFrame = None,
    drop_spotwise: bool = True,
    metric_blacklist: List[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build ``benchmark``, ``column_info`` and ``column_groups`` for
    :func:`funkyheatmappy.funky_heatmap`.

    Column layout (left to right)::

        Tool | Score | <gt/rr/resources means> |
        Per-dataset score [<dataset> (<ratio>) for every dataset x ratio] |
        Ground Truth [M | GE | CT] |
        Repeated Runs [M | GE | CT] |
        Resources

    All plotted values are the mean over ratios *and* datasets, except:
      * the per-dataset-score columns -> that single (ratio, dataset)'s GT/RR
        mean, combined with the (dataset-independent) resource score using the
        same weights as the overall score
      * Resources                     -> a single dataset (see ``prepare_resources``)

    ``score = 0.5 * mean(ground truth) + 0.3 * mean(repeated runs)
              + 0.2 * mean(resources)``
    """
    score_weights = score_weights or {"gt": 0.5, "rr": 0.3, "resources": 0.2}

    metric_mean = mean_over_ratios_datasets(frames)          # tools x metrics
    metrics = list(metric_mean.columns)
    if drop_spotwise:
        metrics = [m for m in metrics if not is_spotwise(m)]
    if metric_blacklist:
        black = set(metric_blacklist)
        # a bare name (e.g. "rmse_c") also drops its weighted twin ("rmse_c_w")
        metrics = [
            m for m in metrics
            if m not in black and strip_weighted(m)[0] not in black
        ]

    gt_metrics = [m for m in metrics if not is_repeated_run(m)]
    rr_metrics = [m for m in metrics if is_repeated_run(m)]

    benchmark = pd.DataFrame(index=metric_mean.index)
    benchmark.index.name = "tool"

    # ---- metric columns (mean over ratios x datasets) ---------------------
    for m in metrics:
        benchmark[m] = metric_mean[m]

    # ---- resources ------------------------------------------------------
    resources = resources.reindex(benchmark.index)
    for c in RESOURCE_COLUMNS:
        benchmark[c] = resources[c]
    benchmark["r_score"] = benchmark[RESOURCE_COLUMNS].mean(axis=1)

    # ---- per (dataset, ratio) overall score ------------------------------
    dataset_score_cols = []
    for ds in datasets:
        for ratio in ratios:
            frame = frames[(ratio, ds)]
            gt_ds = frame[gt_metrics].mean(axis=1)
            rr_ds = frame[rr_metrics].mean(axis=1)
            col = f"score_{ds}_{ratio}"
            benchmark[col] = (
                score_weights["gt"] * gt_ds
                + score_weights["rr"] * rr_ds
                + score_weights["resources"] * benchmark["r_score"]
            )
            dataset_score_cols.append((col, ds, ratio))

    # ---- category means + overall score -------------------------------
    benchmark["gt_score"] = benchmark[gt_metrics].mean(axis=1)
    benchmark["rr_score"] = benchmark[rr_metrics].mean(axis=1)
    benchmark["score"] = (
        score_weights["gt"] * benchmark["gt_score"]
        + score_weights["rr"] * benchmark["rr_score"]
        + score_weights["resources"] * benchmark["r_score"]
    )

    benchmark = benchmark.sort_values("score", ascending=False)
    benchmark.reset_index(inplace=True)
    benchmark["id"] = benchmark["tool"].map(lambda t: TOOL_DISPLAY.get(t, t))
    benchmark.drop(columns="tool", inplace=True)

    # optional resource annotations (index -> tool display name, "_ann" columns)
    if annot is not None:
        annot = annot.rename(
            index=lambda t: TOOL_DISPLAY.get(t, t),
            columns={c: f"{c}_ann" for c in annot.columns},
        )
        benchmark = benchmark.merge(
            annot, how="left", left_on="id", right_index=True
        )

    # ---- column_info --------------------------------------------------
    rows: List[dict] = []
    rows.append({"id": "id", "group": np.nan, "name": "Tool", "geom": "text",
                 "options": {"ha": 0, "width": 3}, "palette": np.nan})
    rows.append({"id": "score", "group": "overall", "name": "Score", "geom": "bar",
                 "options": {"width": 3}, "palette": GROUP2PALETTE["overall"]})

    for cid, cname in [("gt_score", "Ground truth"),
                       ("rr_score", "Repeated runs"),
                       ("r_score", "Resources")]:
        rows.append({"id": cid, "group": "Categories", "name": cname, "geom": "bar",
                     "options": {}, "palette": GROUP2PALETTE["Categories"]})

    for col, ds, ratio in dataset_score_cols:
        rows.append({"id": col, "group": "datasets", "name": f"{ds} ({ratio})",
                     "geom": "funkyrect", "options": {},
                     "palette": GROUP2PALETTE["datasets"]})

    def add_metric_group(group, group_metrics):
        for m in order_metrics(group_metrics):
            rows.append({"id": m, "group": group, "name": metric_label(m),
                         "geom": "funkyrect", "options": {},
                         "palette": GROUP2PALETTE[group]})

    for g in ["gt_c", "gt_g", "gt_ct"]:
        add_metric_group(g, [m for m in gt_metrics if metric_group(m) == g])

    for g in ["rr_c", "rr_g", "rr_ct"]:
        add_metric_group(g, [m for m in rr_metrics if metric_group(m) == g])

    for c in RESOURCE_COLUMNS:
        rows.append({"id": c, "group": "Resources", "name": c, "geom": "rect",
                     "options": {}, "palette": GROUP2PALETTE["Resources"]})
        if annot is not None and f"{c}_ann" in benchmark.columns:
            rows.append({"id": c, "group": "Resources", "name": "", "geom": "text",
                         "options": {"overlay": True, "label": f"{c}_ann",
                                     "size": 1.8},
                         "palette": ""})

    column_info = pd.DataFrame(rows)
    # give id_color / id_size an all-NaN *object* dtype up front: funkyheatmappy
    # otherwise creates them as float64 and then fails to assign strings into
    # them on pandas >= 2.3 (LossySetitemError).
    column_info["id_color"] = pd.Series(np.nan, index=column_info.index, dtype=object)
    column_info["id_size"] = pd.Series(np.nan, index=column_info.index, dtype=object)
    # rows are already emitted left-to-right in GROUP_ORDER; keep that order but
    # make `group` an ordered categorical so downstream sorts are stable.
    column_info["group"] = pd.Categorical(
        column_info["group"].fillna("__none__"),
        categories=["__none__"] + GROUP_ORDER,
        ordered=True,
    )
    column_info = column_info.sort_values("group", kind="stable")
    column_info["group"] = column_info["group"].astype(object).replace(
        "__none__", np.nan
    )
    column_info = column_info.set_index("id", drop=False)

    # ---- column_groups ---------------------------------------------
    groups_present = [g for g in GROUP_ORDER
                      if (column_info["group"] == g).any()]
    column_groups = pd.DataFrame(
        [
            {
                "group": g,
                "palette": GROUP2PALETTE[g],
                "level1": GROUP2LEVEL1[g],
                "level2": GROUP2LEVEL2[g],
            }
            for g in groups_present
        ]
    )

    return benchmark, column_info, column_groups


def funky_heatmap(
    benchmark, column_info, column_groups, palettes=None, legends=None, **kwargs
):
    """Thin wrapper around :func:`funkyheatmappy.funky_heatmap`.

    Works around two incompatibilities of the pinned funkyheatmappy with recent
    matplotlib / pandas:

    * it emits ``nan`` edge-/face-colours for some patches, which matplotlib
      >= 3.9 rejects (``ValueError: Invalid RGBA argument: nan``) -- we patch
      ``matplotlib.colors.to_rgba`` so an invalid colour becomes transparent;
    * its automatic ``bar`` legend builder crashes -- by default we pass
      disabled legend stubs for every palette to skip legend rendering. Pass an
      explicit ``legends`` list to override.
    """
    import math
    import matplotlib.colors as mcolors
    import funkyheatmappy

    if palettes is None:
        palettes = PALETTES

    if legends is None:
        # the pinned funkyheatmappy needs >= 1 enabled legend and its automatic
        # `bar` legend builder is broken, so hand-pick geoms that render.
        legends = [
            {"title": name, "palette": name, "enabled": False}
            for name in palettes
        ]
        legends += [
            {"title": "Score", "palette": "palette2", "enabled": True,
             "geom": "funkyrect"},
            {"title": "Resources", "palette": "palette4", "enabled": True,
             "geom": "rect"},
        ]

    _orig = mcolors.to_rgba

    def _safe_to_rgba(c, alpha=None):
        try:
            if c is None or (isinstance(c, float) and math.isnan(c)):
                return (0.0, 0.0, 0.0, 0.0)
        except (TypeError, ValueError):
            pass
        try:
            return _orig(c, alpha)
        except ValueError:
            return (0.0, 0.0, 0.0, 0.0)

    mcolors.to_rgba = _safe_to_rgba
    try:
        return funkyheatmappy.funky_heatmap(
            benchmark,
            column_info=column_info,
            column_groups=column_groups,
            palettes=palettes,
            legends=legends,
            **kwargs,
        )
    finally:
        mcolors.to_rgba = _orig


# ===========================================================================
# Misc plotting helpers (unchanged)
# ===========================================================================

def plot_spatial_pies(
    df,
    abundance_cols=None,
    x_col="x",
    y_col="y",
    radius=25,
    cmap=plt.cm.tab10,
    figsize=(10, 10),
    title="Spatial pie charts of relative abundances",
):
    """Plot pie charts at spatial coordinates."""
    if abundance_cols is None:
        abundance_cols = [str(i) for i in range(10)]

    fig, ax = plt.subplots(figsize=figsize)

    for _, row in df.iterrows():
        x, y = row[x_col], row[y_col]
        values = row[abundance_cols].to_numpy(dtype=float)
        total = values.sum()
        if total == 0:
            continue
        values = values / total

        start_angle = 0
        for i, v in enumerate(values):
            if v <= 0:
                continue
            wedge = Wedge(
                center=(x, y),
                r=radius,
                theta1=start_angle,
                theta2=start_angle + v * 360,
                facecolor=cmap(i),
                edgecolor="none",
            )
            ax.add_patch(wedge)
            start_angle += v * 360

    ax.set_xlim(df[x_col].min() - 2 * radius, df[x_col].max() + 2 * radius)
    ax.set_ylim(df[y_col].min() - 2 * radius, df[y_col].max() + 2 * radius)
    ax.set_aspect("equal")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(title)

    return fig, ax


def celltype_abundance(directory, prefix, adata_gt, cluster="cell_type"):
    files = list(Path(directory).glob(f"{prefix}*.h5ad"))
    adatas = [sc.read_h5ad(f) for f in files]

    obs_ = list(set.intersection(*(set(a.obs_names) for a in adatas)))
    vars_ = list(set.intersection(*(set(a.var_names) for a in adatas)))

    cellxspot = sum(a[obs_, vars_].X for a in adatas)
    row_sum = np.asarray(cellxspot.sum(axis=1)).ravel()
    cellxspot = cellxspot / row_sum[:, None]
    cellxspot = pd.DataFrame(data=cellxspot, index=obs_, columns=vars_)

    cellxct = pd.get_dummies(adata_gt.obs[cluster]).astype(int)
    spotxct = cellxspot.loc[cellxct.index].T @ cellxct

    return spotxct.div(spotxct.sum(axis=1), axis=0)
