"""Zero-shot, day-ahead Chronos-2 evaluation on the official iFLYTEK-PV test split."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from chronos import Chronos2Pipeline


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path("/data2/USTCAGI2/models/chronos-2")
# Official boundaries documented in the project README (CSV timestamps use UTC).
TEST_START = pd.Timestamp("2024-10-13 09:30")
TEST_END = pd.Timestamp("2024-12-23 23:45")
TEST_POINTS = 6874


def read_data(spec):
    path = ROOT / spec["data_csv"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["csv_sha256"]:
        raise ValueError("The CSV does not match the iFLYTEK-PV release in config.yaml")
    time = spec["time_field"]
    fields = [spec["target"], *spec["history_weather_fields"]]
    frame = pd.read_csv(path, usecols=[time, *fields], float_precision="round_trip")
    frame.index = pd.to_datetime(frame.pop(time), format="%Y/%m/%d %H:%M")
    step = pd.Timedelta(minutes=spec["frequency_minutes"])
    if not frame.index.equals(pd.date_range(frame.index[0], frame.index[-1], freq=step)):
        raise ValueError("Expected a continuous, ordered time axis")
    if not np.isfinite(frame[fields].to_numpy()).all():
        raise ValueError("Non-finite target or weather value")
    test = frame.loc[TEST_START:TEST_END]
    if len(test) != TEST_POINTS or test.index[0] != TEST_START or test.index[-1] != TEST_END:
        raise ValueError("Unexpected test split")
    return frame, test


def forecast_arm(pipeline, frame, days, spec, future_fields):
    target = spec["target"]
    step = pd.Timedelta(minutes=spec["frequency_minutes"])
    history, horizon = spec["history_steps"], spec["horizon_steps"]
    if step * horizon != pd.Timedelta(days=1) or spec["stride_steps"] != horizon:
        raise ValueError("Expected non-overlapping daily forecast windows")
    inputs = []
    for day in days:
        past = frame.loc[pd.date_range(end=day - step, periods=history, freq=step)]
        item = {
            "target": past[target].to_numpy(dtype=np.float32),
            "past_covariates": {
                field: past[field].to_numpy(dtype=np.float32) for field in spec["history_weather_fields"]
            },
        }
        if future_fields:
            dates = pd.date_range(day, periods=horizon, freq=step)
            item["future_covariates"] = {
                field: frame.loc[dates, field].to_numpy(dtype=np.float32) for field in future_fields
            }
        inputs.append(item)

    quantiles, _ = pipeline.predict_quantiles(
        inputs, prediction_length=horizon, quantile_levels=[0.5], context_length=history,
        cross_learning=False, batch_size=64,
    )
    values = torch.stack(quantiles)
    if values.shape != (len(days), 1, horizon, 1) or not values.isfinite().all():
        raise ValueError("Invalid Chronos-2 forecast shape or values")
    index = pd.date_range(days[0], periods=len(days) * horizon, freq=step)
    return pd.Series(values[:, 0, :, 0].flatten().cpu().numpy(), index=index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "chronos2_test")
    args = parser.parse_args()
    spec = yaml.safe_load((ROOT / "config.yaml").read_text())["experiment"]
    frame, test = read_data(spec)
    days = pd.date_range(TEST_START.normalize(), TEST_END.normalize(), freq="D")
    pipeline = Chronos2Pipeline.from_pretrained(
        str(args.model.resolve(strict=True)), device_map=args.device, local_files_only=True,
    )
    predictions = test[[spec["target"]]].copy()
    step = pd.Timedelta(minutes=spec["frequency_minutes"])
    predictions["forecast_origin"] = predictions.index.normalize() - step
    metrics = {}
    for arm, config in spec["arms"].items():
        forecast = forecast_arm(pipeline, frame, days, spec, config["future_weather_fields"])
        predictions[arm] = forecast.loc[test.index].astype("float64")
        errors = predictions[arm] - predictions[spec["target"]]
        mse = float((errors ** 2).mean())
        metrics[arm] = {"MAE": float(errors.abs().mean()), "MSE": mse, "RMSE": mse ** 0.5}

    summary = {
        "model": str(args.model.resolve()), "chronos_forecasting": version("chronos-forecasting"),
        "torch": str(torch.__version__), "device": args.device, "csv_sha256": spec["csv_sha256"],
        "split": "test", "start_utc": str(TEST_START), "end_utc": str(TEST_END),
        "points_per_arm": len(test), "forecast_days": len(days), "point_quantile": 0.5,
        "history_steps": spec["history_steps"], "horizon_steps": spec["horizon_steps"],
        "history_weather_fields": spec["history_weather_fields"], "arms": spec["arms"], "metrics": metrics,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output / "predictions.csv", index_label="target_time")
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
