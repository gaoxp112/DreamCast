"""Plot aligned validation forecasts and measure changes in their 15-minute slopes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from plot_pilot_windows import ROOT, WEATHER, legend_handles, plt


COLORS = {"DreamCast": "#bd5116", "Chronos-2": "#126ca5", "TimesFM-3.0": "#00805b"}


def plot_arm(samples, data, spec, arm, windows, output):
    fig, axes = plt.subplots(2, len(windows), squeeze=False, sharex="col", sharey="row",
                             figsize=(6.7 * len(windows), 5.9), height_ratios=[2.6, 1])
    fig.subplots_adjust(left=.07, right=.985, top=.78, bottom=.19, hspace=.15, wspace=.15)
    fields = spec["history_weather_fields"]
    future_fields = spec["arms"][arm]["future_weather_fields"]
    frequency = pd.Timedelta(minutes=spec["frequency_minutes"])
    history, horizon = spec["history_steps"], spec["horizon_steps"]
    title = "可见次日天气" if future_fields else "仅用历史功率和天气"
    fig.text(.065, .94, f"{arm} 组  |  {title}", fontsize=21, weight="bold")
    fig.legend(handles=legend_handles([("历史功率", "#929aa2"), ("真实值", "#111111"), *COLORS.items()]),
               loc="upper left", bbox_to_anchor=(.058, .908), ncol=5)
    metrics = {}
    for col, window in enumerate(windows):
        power, covariates = axes[:, col]
        scored = samples.loc[samples["window"] == window].set_index("target_time_utc")
        start = scored.index[0]
        history_times = pd.date_range(end=start - frequency, periods=history, freq=frequency)
        forecast_times = pd.date_range(start, periods=horizon, freq=frequency)
        assert scored.index.equals(forecast_times)
        assert scored["forecast_origin_utc"].eq(history_times[-1]).all()
        data_slice = data.loc[history_times.append(forecast_times)]
        actual = scored["actual"]
        np.testing.assert_array_equal(actual, data_slice[spec["target"]].iloc[history:])
        assert np.isfinite(data_slice.to_numpy()).all()
        time = np.arange(-history, horizon) * (frequency / pd.Timedelta(hours=1))
        x = np.where(time < 0, time / 4, time)
        power.plot(x[:history], data_slice[spec["target"]].iloc[:history], color="#929aa2", lw=1.2)
        power.plot(x[history:], actual, color="#111111", lw=2.0, zorder=5)
        metrics[window] = {}
        for model, color in COLORS.items():
            forecast = scored[f"{model} {arm}"]
            assert np.isfinite(forecast).all()
            power.plot(x[history:], forecast, color=color, lw=1.5)
            metrics[window][model] = float((forecast - actual).abs().mean())
        labels = "  ·  ".join(f"{model} {mae:.2f}" for model, mae in metrics[window].items())
        power.set_title(f"{window}  {start:%Y-%m-%d}\nMAE  {labels}", fontsize=10, loc="left", pad=9)

        for field in fields:
            values = data_slice[field] if field in future_fields else data_slice[field].iloc[:history]
            span = values.max() - values.min()
            scaled = (values - values.min()) / span if span else values * 0
            covariates.plot(x[:len(values)], scaled, color=WEATHER[field][1], lw=1.15, alpha=.95)
        if not future_fields:
            covariates.text(12, .5, "预测时无次日天气输入", ha="center", va="center", color="#616a71")

        for axis in (power, covariates):
            axis.axvspan(x[0], 0, color="#eff2f4", zorder=-4)
            axis.axvline(0, color="#839099", lw=.9)
            axis.set_xlim(x[0], x[-1] + .25)
            axis.grid(axis="y", color="#e1e5e7", lw=.6, zorder=-2)
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.spines["bottom"].set_color("#ccd2d6")
            axis.tick_params(length=0, pad=4)
        covariates.set_ylim(-.06, 1.06)
        covariates.set_yticks([0, 1])
        covariates.set_xticks([-6, -3, 0, 4, 8, 12, 16, 20, 23.75],
                             ["前日\n00:00", "前日\n12:00", "00:00", "04:00", "08:00",
                              "12:00", "16:00", "20:00", "23:45"], fontsize=9)
    axes[0, 0].set_ylabel("实发功率")
    axes[1, 0].set_ylabel("天气（缩放）")
    fig.legend(handles=legend_handles([WEATHER[field] for field in fields]),
               loc="lower left", bbox_to_anchor=(.058, .055), ncol=4, fontsize=9)
    fig.text(.067, .032, "UTC。灰底为前一天历史，时间轴压缩为 1/4。"
             "天气按本窗口可见数据逐列缩放至 0–1。", fontsize=9, color="#49525a")
    fig.savefig(output / f"forecast_{arm}.png", dpi=165)
    plt.close(fig)
    return metrics


def smoothness(samples, horizon):
    rows = []
    series = ["actual"] + [f"{model} {arm}" for arm in ("A", "B") for model in COLORS]
    for window, group in samples.groupby("window", sort=True):
        assert len(group) == horizon
        for column in series:
            values = group[column].to_numpy()
            assert np.isfinite(values).all()
            rows.append({"window": window, "series": column,
                         "total_variation": float(np.abs(np.diff(values)).sum()),
                         "slope_variation": float(np.abs(np.diff(values, n=2)).sum())})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=ROOT / "outputs/dreamcast_vs_baselines_validation_w01_w20")
    parser.add_argument("--windows", nargs="+", default=["W01", "W20"])
    args = parser.parse_args()
    provenance_path = args.comparison / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    pilot = Path(provenance["dreamcast_run"])
    manifest_path = pilot / "A_manifest.json"
    spec = json.loads(manifest_path.read_text())["experiment"]
    assert spec == json.loads((pilot / "B_manifest.json").read_text())["experiment"]
    source = Path(provenance["dataset"])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == spec["csv_sha256"]
    date = spec["time_field"]
    fields = [spec["target"], *spec["history_weather_fields"]]
    data = pd.read_csv(source, usecols=[date, *fields], float_precision="round_trip")
    data.index = pd.to_datetime(data.pop(date), format="%Y/%m/%d %H:%M")
    prediction_path = args.comparison / "predictions.csv"
    samples = pd.read_csv(prediction_path, parse_dates=["target_time_utc", "forecast_origin_utc"],
                          float_precision="round_trip")
    assert set(args.windows) <= set(samples["window"])
    output = args.comparison / "smoothness"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "legend.frameon": False, "axes.unicode_minus": False})
    metrics = {arm: plot_arm(samples, data, spec, arm, args.windows, output) for arm in ("A", "B")}
    variation = smoothness(samples, spec["horizon_steps"])
    variation.to_csv(output / "window_variation.csv", index=False)
    summary = variation.groupby("series", as_index=False)[["total_variation", "slope_variation"]].mean()
    summary.to_csv(output / "mean_variation.csv", index=False)
    (output / "manifest.json").write_text(json.dumps({
        "windows": args.windows, "aligned_predictions": str(prediction_path),
        "comparison_provenance": str(provenance_path), "experiment_manifest": str(manifest_path),
        "observations": str(source), "history_covariates": spec["history_weather_fields"],
        "arm_settings": spec["arms"], "weather_display_scaling": "per window and field, min-max over visible values",
        "window_mae": metrics, "slope_variation": "sum of absolute second differences within each 96-point forecast",
    }, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
