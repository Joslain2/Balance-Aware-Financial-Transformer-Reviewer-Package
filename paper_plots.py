"""Draw manuscript figures from computed dataframes, without stored result values.

Plot-source provenance: visual styling and layout are adapted directly from
``output/baft_results_overleaf/reproduce/plot_compact_ablation.py`` and
``output/baft_results_overleaf/reproduce/training_efficiency/plot_efficiency.py``
(the latter's ``plot_combined`` function). These functions accept the notebook's
recomputed measurements; they do not load reference tables, train models, or
substitute values from the original plotting scripts. Annotation coordinates,
axis limits, ticks, colors, and protocol labels preserve the manuscript layout.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


MODELS = (
    ("gru", "GRU", "#777777", "o", "--"),
    ("transformer", "Transformer", "#0072B2", "s", "-"),
    ("time_transformer", "Time-aware Tr.", "#CC79A7", "^", ":"),
    ("baft_latent", "BAFT latent", "#E69F00", "D", "--"),
    ("baft_accounting", "BAFT accounting", "#009E73", "v", "-."),
    ("baft_full", "BAFT full", "#D55E00", "o", "-"),
)

_BASE_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 7.2,
    "axes.labelsize": 7.1, "axes.linewidth": .6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": "white",
}


def _columns(frame, required, name):
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} lacks required columns: {sorted(missing)}")


def _finite_nonnegative(values, label):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{label} must contain finite, nonnegative values")
    return values


def _save(fig, output_dir, stem, *, dpi, title, author=None, all_text=False):
    """Check the source layout's text bounds, export three formats, and close."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {extension: output / f"{stem}.{extension}"
             for extension in ("pdf", "png", "svg")}
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        if all_text:
            texts = fig.findobj(match=matplotlib.text.Text)
        else:
            texts = list(fig.texts)
            for ax in fig.axes:
                texts.extend([ax.title, ax._left_title, ax.xaxis.label, ax.yaxis.label])
            for legend in fig.legends:
                texts.extend(legend.get_texts())
        for text in texts:
            if not text.get_visible() or not text.get_text():
                continue
            box = text.get_window_extent(renderer)
            if (box.x0 < -.5 or box.y0 < -.5
                    or box.x1 > fig.bbox.width + .5
                    or box.y1 > fig.bbox.height + .5):
                raise ValueError(f"Text extends outside canvas: {text.get_text()}")
        metadata = {"Title": title, "CreationDate": None, "ModDate": None}
        if author is not None:
            metadata["Author"] = author
        fig.savefig(paths["pdf"], metadata=metadata)
        fig.savefig(paths["png"], dpi=dpi)
        fig.savefig(paths["svg"])
    finally:
        plt.close(fig)
    paths["figure"] = fig
    return paths


def plot_ablation(frozen_dataframe, output_dir):
    """Export the compact ablation figure from recomputed frozen-table rows.

    Required columns: ``model``, ``condition``, ``metric``, ``estimate``,
    ``seed_sd``. Accounting uses ``validation_gate_native``; acceleration uses
    ``latent_native``. Returns a mapping from format to output ``Path``.
    """
    _columns(frozen_dataframe, ("model", "condition", "metric", "estimate", "seed_sd"),
             "frozen_dataframe")
    metrics = (
        ("operational_accounting_residual_mae", "validation_gate_native",
         "(a) Accounting coherence", "Residual MAE", 185, [0, 50, 100, 150]),
        ("latent_acceleration_mse", "latent_native", "(b) Latent continuity",
         "Acceleration MSE", 34, [0, 10, 20, 30]),
    )
    series = (
        (("time_transformer", "baft_latent"), "#777777", "s", "--", -.035,
         "Financial controls off"),
        (("baft_accounting", "baft_full"), "#0072B2", "o", "-", .035,
         "Financial controls on"),
    )
    lookup = {}
    for metric, condition, *_ in metrics:
        for models, *_ in series:
            for model in models:
                rows = frozen_dataframe.loc[
                    (frozen_dataframe["model"] == model)
                    & (frozen_dataframe["condition"] == condition)
                    & (frozen_dataframe["metric"] == metric)]
                if len(rows) != 1:
                    raise ValueError(f"Expected one row for {model}/{condition}/{metric}; got {len(rows)}")
                values = _finite_nonnegative(rows.iloc[0][["estimate", "seed_sd"]],
                                             f"{model}/{metric}")
                lookup[model, metric] = dict(mean=values[0], sample_sd=values[1])

    style = dict(_BASE_STYLE, **{
        "axes.titlesize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    })
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(11.5 / 2.54, 5.6 / 2.54))
        fig.subplots_adjust(left=.12, right=.975, bottom=.25, top=.86, wspace=.48)
        for ax, (metric, condition, title, ylabel, upper, ticks) in zip(axes, metrics):
            for models, color, marker, linestyle, offset, label in series:
                rows = [lookup[model, metric] for model in models]
                xs = [offset, 1 + offset]
                ys = [row["mean"] for row in rows]
                errs = [row["sample_sd"] for row in rows]
                ax.errorbar(xs, ys, yerr=errs, color=color, marker=marker,
                            linestyle=linestyle, capsize=2, linewidth=.9,
                            markersize=3.5, markerfacecolor="white" if marker == "s" else color,
                            label=label)
                if metric.startswith("operational"):
                    for x, y, err in zip(xs, ys, errs):
                        ax.annotate(f"{y:.2f}", (x, y + err), xytext=(0, 5),
                                    textcoords="offset points", ha="center", fontsize=6.6,
                                    color=color)
            if metric == "latent_acceleration_mse":
                for model, x, y, color in (
                    ("time_transformer", .23, 24.2, "#666666"),
                    ("baft_accounting", .04, 31, "#0072B2"),
                    ("baft_latent", .75, 2, "#666666"),
                    ("baft_full", 1.01, 6.6, "#0072B2"),
                ):
                    ax.text(x, y, f"{lookup[model, metric]['mean']:.2f}",
                            ha="center", fontsize=6.6, color=color)
            ax.set(title=title, ylabel=ylabel, xlim=(-.28, 1.28), ylim=(0, upper))
            ax.set_xticks([0, 1], ["Latent off", "Latent on"])
            ax.set_yticks(ticks)
            ax.grid(axis="y", color="#dddddd", linewidth=.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#999999")
            ax.tick_params(length=2.5, width=.6)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.54, .025),
                   ncol=2, frameon=False, fontsize=7)
        return _save(fig, output_dir, "baft_ablation_compact", dpi=300,
                     title="BAFT ablation: recorded accounting and latent coherence",
                     all_text=True)


def _format_axis(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontweight="semibold", pad=8)
    ax.set_xlabel(xlabel, labelpad=4)
    ax.set_ylabel(ylabel, labelpad=4)
    ax.grid(axis="y", color="#DEDEDE", linewidth=.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(width=.6, length=2.5)


def plot_efficiency(epoch_summary_dataframe, scaling_dataframe, output_dir):
    """Export the original combined training-cost and step-scaling layout.

    Epoch input requires ``model``, ``epoch``, ``cumulative_seconds_mean`` and
    ``cumulative_seconds_sample_sd``. Scaling requires ``model``,
    ``history_length``, ``mean_trial_median_ms`` and ``sample_sd_trial_median_ms``;
    the original benchmark summary's ``length``, ``mean_seed_median_seconds``
    and ``sd_seed_median_seconds`` columns are also accepted and converted to ms.
    No measurements are loaded from disk or manually entered.
    """
    _columns(epoch_summary_dataframe, ("model", "epoch", "cumulative_seconds_mean",
                                       "cumulative_seconds_sample_sd"),
             "epoch_summary_dataframe")
    scaling = scaling_dataframe.copy()
    plotted_columns = ("model", "history_length", "mean_trial_median_ms",
                       "sample_sd_trial_median_ms")
    if not set(plotted_columns).issubset(scaling.columns):
        _columns(scaling, ("model", "length", "mean_seed_median_seconds",
                           "sd_seed_median_seconds"), "scaling_dataframe")
        scaling["history_length"] = scaling["length"]
        scaling["mean_trial_median_ms"] = 1000 * scaling["mean_seed_median_seconds"].astype(float)
        scaling["sample_sd_trial_median_ms"] = 1000 * scaling["sd_seed_median_seconds"].astype(float)

    epoch_rows, scaling_rows = {}, {}
    for model, *_ in MODELS:
        epochs = epoch_summary_dataframe.loc[epoch_summary_dataframe["model"] == model].sort_values("epoch")
        scaled = scaling.loc[scaling["model"] == model].sort_values("history_length")
        if epochs.empty or epochs["epoch"].duplicated().any():
            raise ValueError(f"Missing or duplicate epoch summaries for {model}")
        if scaled.empty or scaled["history_length"].duplicated().any():
            raise ValueError(f"Missing or duplicate scaling summaries for {model}")
        for column in ("epoch", "cumulative_seconds_mean", "cumulative_seconds_sample_sd"):
            _finite_nonnegative(epochs[column], f"{model}/{column}")
        for column in plotted_columns[1:]:
            _finite_nonnegative(scaled[column], f"{model}/{column}")
        epoch_rows[model] = epochs
        scaling_rows[model] = scaled

    style = dict(_BASE_STYLE, **{
        "axes.titlesize": 7.8, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
        "svg.fonttype": "none",
    })
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(11.5 / 2.54, 6.7 / 2.54))
        fig.subplots_adjust(left=.12, right=.975, bottom=.39, top=.86, wspace=.43)
        handles = []
        for model, label, color, marker, linestyle in MODELS:
            rows = epoch_rows[model]
            epoch = rows["epoch"].to_numpy(dtype=float)
            times = rows["cumulative_seconds_mean"].to_numpy(dtype=float)
            sd = rows["cumulative_seconds_sample_sd"].to_numpy(dtype=float)
            handle, = axes[0].plot(epoch, times, color=color, label=label, marker=marker,
                                   markersize=2.8, linestyle=linestyle,
                                   linewidth=1.3 if model == "baft_full" else .95)
            axes[0].fill_between(epoch, times - sd, times + sd, color=color, alpha=.08,
                                 linewidth=0)
            scaled = scaling_rows[model]
            axes[1].errorbar(scaled["history_length"], scaled["mean_trial_median_ms"],
                             yerr=scaled["sample_sd_trial_median_ms"], color=color,
                             marker=marker, linestyle=linestyle,
                             linewidth=1.3 if model == "baft_full" else .95,
                             markersize=2.8, capsize=1.7, elinewidth=.65)
            handles.append(handle)
        _format_axis(axes[0], "(a) Recorded training cost", "Completed epoch", "Cumulative time (s)")
        axes[0].set_xlim(.7, 8.3)
        axes[0].set_xticks([1, 2, 4, 6, 8])
        axes[0].set_ylim(bottom=0)
        _format_axis(axes[1], "(b) Training-step scaling", "History length (events)", "Training step (ms)")
        axes[1].set_xlim(20, 105)
        axes[1].set_xticks([25, 50, 75, 100])
        axes[1].set_ylim(bottom=0)
        fig.legend(handles, [model[1] for model in MODELS], loc="lower center",
                   bbox_to_anchor=(.53, .08), ncol=3, frameon=False, fontsize=6.7,
                   columnspacing=1.0, handlelength=2.0)
        fig.text(.52, .018,
                 "(a) Training + validation, batch 512.  (b) Step benchmark, batch 128.",
                 ha="center", fontsize=6.1, color="#444444")
        return _save(fig, output_dir, "baft_training_efficiency_scalability", dpi=400,
                     title="baft training efficiency scalability")
