"""Render the three Phase 4A figures with a headless Matplotlib backend."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from src.eval.phase4 import MODEL_SPECS

FIGURES = ("phase4_calibration.png", "phase4_slices.png", "phase4_gates.png")
COLORS = ("#496580", "#007F75", "#B85A33")
METHODS = ("Raw", "LogitBias", "Platt")
SLICE_LABELS = {"user_clicks": "User clicks", "history": "Purchase history", "ad_frequency": "Ad frequency"}


def calibration_figure(calibration):
    fig = Figure(figsize=(13, 5.3), layout="constrained")
    axes = fig.subplots(2, 3, gridspec_kw={"height_ratios": (3, 2)})
    for index, (model, stats) in enumerate(calibration.items()):
        curve, bars = axes[:, index]
        for method, color in zip(METHODS, COLORS):
            bins = stats["reliability"][method]
            observed = [row["mean_true"] for row in bins]
            predicted = [row["mean_pred"] for row in bins]
            curve.plot(predicted, observed, "o-", ms=3, color=color, label=method)
        top = max(curve.get_xlim()[1], curve.get_ylim()[1])
        curve.plot([0, top], [0, top], "--", color="0.6", linewidth=1)
        curve.set(xlim=(0, top), ylim=(0, top), xlabel="Mean prediction", title=model)
        methods = (*METHODS, "Isotonic")
        bars.bar(methods, [stats["metrics"][method]["qece"] for method in methods], color=(*COLORS, "#79558A"))
        for ax in (curve, bars):
            ax.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Observed conversion rate")
    axes[1, 0].set_ylabel("QECE")
    axes[0, 0].legend(fontsize=8)
    return fig


def slices_figure(slices, uplift):
    fig = Figure(figsize=(13, 9), layout="constrained")
    axes = fig.subplots(4, 3)
    for column, (group, buckets) in enumerate(slices.items()):
        x = np.arange(len(buckets))
        for row, (key, label) in enumerate((("gauc", "GAUC"), ("auc", "AUC"))):
            scores, relative = axes[row, column], axes[row + 2, column]
            for index, (model, color) in enumerate(zip(MODEL_SPECS, COLORS)):
                y = [models[model]["Platt"][key] for models in buckets.values()]
                scores.plot(x, np.asarray(y, dtype=float), "o-", color=color, label=model)
                if index:
                    delta = [models[model][key] for models in uplift[group].values()]
                    relative.bar(x + (index - 1.5) * 0.32, np.asarray(delta, dtype=float), 0.32, color=color)
            relative.axhline(0, color="0.6", linewidth=0.8)
            if column == 0:
                scores.set_ylabel(label)
                relative.set_ylabel(f"{label} vs BASE (%)")
        axes[0, column].set_title(SLICE_LABELS[group])
        for ax in axes[:, column]:
            ax.set_xticks(x, buckets)
            ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3)
    return fig


def gates_figure(gates):
    fig = Figure(figsize=(13, 6), layout="constrained")
    axes = fig.subplots(2, 2)
    overall, history, clicks, attribution = axes.flat
    mean = np.asarray(gates["overall"]["all"]["mean"])
    heat = overall.imshow(mean, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    overall.set_title("All validation clicks")
    overall.set_xticks(range(4), gates["views"])
    overall.set_yticks(range(3), gates["layers"])
    for row, layer in enumerate(mean):
        for col, value in enumerate(layer):
            overall.text(col, row, f"{value:.3f}", ha="center", va="center", color="white" if value < 0.55 else "black")
    labels = [f"{layer}\n{view}" for layer in gates["layers"] for view in gates["views"]]
    comparisons = {
        group: np.asarray([
            np.asarray(stats["mean"]).ravel() - mean.ravel() if stats["count"] else np.full(len(labels), np.nan)
            for stats in gates[group].values()
        ])
        for group in ("history", "user_clicks", "attribution")
    }
    limit = max(0.001, *(np.nanmax(np.abs(values)) for values in comparisons.values()))
    for ax, group, title in (
        (history, "history", "Purchase history"),
        (clicks, "user_clicks", "User clicks"),
        (attribution, "attribution", "Attribution"),
    ):
        difference = ax.imshow(comparisons[group], vmin=-limit, vmax=limit, cmap="RdBu_r", aspect="auto")
        ax.set_title(f"{title} vs overall")
        ax.set_yticks(range(len(gates[group])), gates[group])
        ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right", fontsize=7)
    fig.colorbar(heat, ax=overall, label="Mean gate weight")
    fig.colorbar(difference, ax=[history, clicks, attribution], label="Mean weight difference", shrink=0.85)
    return fig


def save_figures(directory, summary):
    directory.mkdir(parents=True, exist_ok=True)
    jobs = (
        (calibration_figure, (summary["calibration"],)),
        (slices_figure, (summary["slices"], summary["relative_uplift_pct_vs_base"])),
        (gates_figure, (summary["gates"],)),
    )
    for filename, (draw, args) in zip(FIGURES, jobs):
        fig = draw(*args)
        FigureCanvasAgg(fig)
        fig.savefig(directory / filename, dpi=180)
