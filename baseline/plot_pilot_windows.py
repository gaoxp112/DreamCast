"""Render the aligned W01/W02 comparison and calculate rolling three-hour error shares."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"DreamCast": "#bd5116", "Chronos-2": "#126ca5"}
WEATHER = {
    "station_direct_radiation_fused": ("三站直接辐射", "#9c6100"),
    "shortwave_radiation_fused": ("总短波辐射", "#864fac"),
    "sunshine_duration_fused": ("日照时长", "#008371"),
    "cloud_cover_high_fused": ("高云云量", "#747a90"),
}


def legend_handles(labels):
    return [Line2D([], [], color=color, lw=2.2, label=label) for label, color in labels]


def draw(arm, spec, data, rows, metrics, out):
    fig, axes = plt.subplots(3, 2, figsize=(14, 7.9), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [2.3, 1.65, 0.88]})
    fig.subplots_adjust(left=.065, right=.986, top=.807, bottom=.137, wspace=.15, hspace=.16)
    future = spec["arms"][arm]["future_weather_fields"]
    fig.text(.061, .946, f"{arm} 组  |  " + ("可见次日天气" if future else "仅用历史功率和天气"),
             fontsize=22, weight="bold")
    fig.legend(handles=legend_handles([("历史功率", "#929aa2"), ("真实值", "#111111"), *MODELS.items()]),
               loc="upper left", bbox_to_anchor=(.054,.928), ncol=4)
    out_metrics = []
    for col, (window, sample) in enumerate(rows.groupby("window", sort=True)):
        power, error, weather = axes[:, col]
        start = sample.index[0]
        freq = pd.Timedelta(minutes=15)
        timeline = pd.date_range(start - 96 * freq, periods=192, freq=freq)
        assert sample.index.equals(timeline[96:]) and len(sample) == 96
        source = data.loc[timeline]
        np.testing.assert_allclose(sample.actual, source[spec["target"]].iloc[96:], rtol=1e-14, atol=1e-14)
        assert np.isfinite(source[[spec["target"], *spec["history_weather_fields"]]]).all().all()
        assert np.isfinite(sample[["actual", *MODELS]]).all().all()
        hours = np.arange(-96, 96) * .25
        # Compress only the preceding day to leave more room for quarter-hour forecasts.
        x = np.where(hours < 0, hours / 4, hours)
        power.plot(x[:96], source[spec["target"]].iloc[:96], color="#929aa2", lw=1.35)
        power.plot(x[96:], sample.actual, color="#111111", lw=2.1, zorder=5)
        labels = []
        for model, color in MODELS.items():
            power.plot(x[96:], sample[model], color=color, lw=1.55)
            residual = sample[model] - sample.actual
            absolute = residual.abs()
            error.plot(x[96:], absolute, color=color, lw=1.65)
            mae = float(absolute.mean())
            assert np.isclose(mae, metrics.loc[(arm, window, model), "MAE"])
            labels.append(f"{model}  {mae:.2f}")
            end = absolute.rolling(12).sum().idxmax()
            begin = end - 11 * freq
            peak = absolute.idxmax()
            out_metrics.append({"arm": arm, "window": window, "model": model, "MAE": mae,
                                "worst_3h_start": str(begin), "worst_3h_end_exclusive": str(end+freq),
                                "share": absolute.loc[begin:end].sum()/absolute.sum(),
                                "peak_time": str(peak), "error_at_peak_pred_minus_actual": residual.at[peak]})
        power.set_title(f"{window}   {start:%Y-%m-%d}      |      MAE   " + "   ·   ".join(labels),
                        fontsize=11, loc="left", pad=10)
        for field in spec["history_weather_fields"]:
            vals = source[field] if field in future else source[field].iloc[:96]
            scaled = (vals-vals.min())/(vals.max()-vals.min()) if vals.max()>vals.min() else vals*0
            weather.plot(x[:len(vals)], scaled, color=WEATHER[field][1], lw=1.15, alpha=.92)
        if not future:
            weather.text(12, .5, "预测时无次日天气输入", ha="center", va="center", color="#616a71")
        for ax in (power, error, weather):
            ax.axvspan(-6, 0, color="#eff2f4", zorder=-4)
            ax.axvline(0, color="#839099", lw=.9)
            ax.grid(axis="y", color="#e1e5e7", lw=.6, zorder=-2)
            ax.spines[["top","right","left"]].set_visible(False)
            ax.spines["bottom"].set_color("#ccd2d6")
            ax.tick_params(length=0, pad=4)
            ax.set_xlim(-6,24)
        power.set_ylim(-1.5,24)
        error.set_ylim(-.65,21)
        weather.set_ylim(-.1,1.13)
        weather.set_yticks([0,1])
        weather.set_xticks([-6,-3,0,4,8,12,16,20,23.75],
                           ["前日\n00:00","前日\n12:00","00:00","04:00","08:00","12:00","16:00","20:00","23:45"], fontsize=9)
    for ax, label in zip(axes[:,0], ["功率", "绝对误差", "天气（缩放）"]):
        ax.set_ylabel(label)
    fig.legend(handles=legend_handles(WEATHER.values()), loc="lower left", bbox_to_anchor=(.054,.039), ncol=4, fontsize=9)
    fig.text(.064, .021, "时间为 UTC。灰底是前一天历史（时间轴压缩为 1/4）；竖线为预测日 00:00。每个天气字段按本窗口可见范围独立缩放至 0–1。", fontsize=9, color="#49525a")
    fig.savefig(out / f"forecast_{arm}.png", dpi=165)
    plt.close(fig)
    return out_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=ROOT/"outputs/chronos2_vs_dreamcast_93995")
    parser.add_argument("--pilot", type=Path, default=ROOT/"outputs/deepseek_v41_flash_pilot")
    args = parser.parse_args()
    plt.rcParams.update({"font.family":"Noto Sans CJK JP", "legend.frameon":False, "axes.unicode_minus":False})
    predictions = args.comparison/"predictions.csv"
    metrics_path = args.comparison/"metrics.csv"
    samples = pd.read_csv(predictions, parse_dates=["target_time"]).set_index("target_time")
    metrics = pd.read_csv(metrics_path).set_index(["arm","window","model"])
    output = args.comparison/"plots"
    output.mkdir(exist_ok=True)
    manifests = {}
    errors = []
    for arm in ["A","B"]:
        path = args.pilot/f"{arm}_manifest.json"
        spec = json.loads(path.read_text())["experiment"]
        data_path = ROOT/spec["data_csv"]
        data = pd.read_csv(data_path, float_precision="round_trip")
        data.index = pd.to_datetime(data[spec["time_field"]], format="%Y/%m/%d %H:%M")
        arm_rows = samples.loc[samples.arm==arm]
        assert set(arm_rows.window)=={"W01","W02"}
        errors.extend(draw(arm,spec,data,arm_rows,metrics,output))
        manifests[arm] = {"run":str(path),"data":str(data_path),"past_weather":spec["history_weather_fields"],
                          "future_weather":spec["arms"][arm]["future_weather_fields"]}
    (output/"manifest.json").write_text(json.dumps({"predictions":str(predictions),"metrics":str(metrics_path),
        "arms":manifests,"weather_scaling":"per window and field, min-max over visible data only",
        "windows":errors},indent=2))
