"""Evaluate local forecasting checkpoints on all official iFLYTEK-PV splits."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from chronos import BaseChronosPipeline

from evaluate_chronos2 import ROOT, TEST_END, TEST_START, forecast_arm, read_data


CHECKPOINTS = Path("/data2/USTCAGI2/models")
MODELS = {
    "timesfm-3.0": "timesfm-3.0-pytorch",
    "chronos-2": "chronos-2",
    "chronos-bolt-small": "chronos-bolt-small",
}
SPLITS = {
    "train": ("2024-01-01 00:00", "2024-09-07 14:00", 24057),
    "validation": ("2024-09-07 14:15", "2024-10-13 09:15", 3437),
    "test": (TEST_START, TEST_END, 6874),
}


def predict(pipeline, model, spec, frame, days, mode):
    horizon = spec["horizon_steps"]
    history = spec["history_steps"]
    step = pd.Timedelta(minutes=spec["frequency_minutes"])
    if model == "chronos-2" and mode != "target_only":
        fields = spec["arms"][mode]["future_weather_fields"]
        return forecast_arm(pipeline, frame, days, spec, fields).astype("float64")

    target = spec["target"]
    contexts = []
    weather = []
    fields = spec["history_weather_fields"]
    for day in days:
        past = pd.date_range(end=day - step, periods=history, freq=step)
        contexts.append(frame.loc[past, target].to_numpy(dtype=np.float32))
        if mode == "A":
            dates = pd.date_range(past[0], periods=history + horizon, freq=step)
            weather.append(frame.loc[dates, fields].to_numpy(dtype=np.float32).T)
        elif mode == "B":
            weather.append(frame.loc[past, fields].to_numpy(dtype=np.float32).T)

    predictions = []
    for offset in range(0, len(days), 32):
        batch = slice(offset, offset + 32)
        if model == "timesfm-3.0":
            result = pipeline.predict_batch(
                contexts[batch], horizon,
                past_only_covariates=weather[batch] if mode == "B" else None,
                past_future_covariates=weather[batch] if mode == "A" else None,
            )
            predictions.extend(item.forecast for item in result)
        elif model == "chronos-bolt-small":
            quantiles, _ = pipeline.predict_quantiles(
                torch.from_numpy(np.stack(contexts[batch])),
                prediction_length=horizon, quantile_levels=[0.5],
            )
            predictions.extend(quantiles[..., 0].cpu().numpy())
        else:
            quantiles, _ = pipeline.predict_quantiles(
                contexts[batch], prediction_length=horizon, quantile_levels=[0.5],
                context_length=history, cross_learning=False,
            )
            predictions.extend(item[0, :, 0].cpu().numpy() for item in quantiles)
    values = np.stack(predictions)
    if values.shape != (len(days), horizon) or not np.isfinite(values).all():
        raise ValueError(f"Invalid forecasts for {model} {mode}: {values.shape}")
    index = pd.date_range(days[0], periods=len(days) * horizon, freq=step)
    return pd.Series(values.ravel(), index=index, dtype="float64")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    spec = yaml.safe_load((ROOT / "config.yaml").read_text())["experiment"]
    frame, _ = read_data(spec)
    step = pd.Timedelta(minutes=spec["frequency_minutes"])
    horizon = spec["horizon_steps"]
    if horizon * step != pd.Timedelta(days=1) or spec["stride_steps"] != horizon:
        raise ValueError("Expected non-overlapping daily forecast windows")
    first_origin = (frame.index[0] + spec["history_steps"] * step).ceil("D")
    days = pd.date_range(first_origin, frame.index[-1].normalize(), freq="D")
    if days[-1] + (horizon - 1) * step != frame.index[-1]:
        raise ValueError("Dataset should end at the last step of a forecast day")
    predictions = frame.loc[first_origin:, [spec["target"]]].copy()
    predictions["forecast_origin"] = predictions.index.normalize() - step

    checkpoint = (args.checkpoint or CHECKPOINTS / MODELS[args.model]).resolve(strict=True)
    metadata = {"torch": str(torch.__version__), "chronos_forecasting": version("chronos-forecasting")}
    if args.model == "timesfm-3.0":
        import timesfm3
        from timesfm3 import TimesFM3Forecaster

        pipeline = TimesFM3Forecaster.from_pretrained(
            str(checkpoint), device=args.device, local_files_only=True, per_core_batch_size=8,
        )
        metadata["timesfm3_source"] = str(Path(timesfm3.__file__).resolve())
    else:
        pipeline = BaseChronosPipeline.from_pretrained(
            str(checkpoint), device_map=args.device, local_files_only=True,
        )

    modes = ["target_only"]
    if args.model != "chronos-bolt-small":
        modes += list(spec["arms"])
    print(f"{args.model}: {len(days)} forecast windows on {args.device}", flush=True)
    for mode in modes:
        print(f"Predicting {mode}", flush=True)
        predictions[mode] = predict(pipeline, args.model, spec, frame, days, mode)
    if not np.isfinite(predictions[modes].to_numpy()).all():
        raise ValueError("Forecasts do not cover the complete expected timeline")

    metrics = []
    predictions["split"] = ""
    for split, (start, end, official_points) in SPLITS.items():
        if len(frame.loc[start:end]) != official_points:
            raise ValueError(f"Unexpected official {split} split")
        scored = predictions.loc[start:end]
        predictions.loc[scored.index, "split"] = split
        for mode in modes:
            error = scored[mode] - scored[spec["target"]]
            mse = float(error.pow(2).mean())
            metrics.append({
                "model": args.model, "split": split, "mode": mode,
                "points": len(scored), "official_points": official_points,
                "MAE": float(error.abs().mean()), "MSE": mse, "RMSE": mse ** 0.5,
            })
    if (predictions["split"] == "").any():
        raise ValueError("Encountered forecast times outside the official splits")
    args.output.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(args.output / "predictions.csv", index_label="target_time")
    pd.DataFrame(metrics).to_csv(args.output / "metrics.csv", index=False)
    summary = {
        "model": args.model, "checkpoint": str(checkpoint), "device": args.device,
        "csv_sha256": spec["csv_sha256"], "target": spec["target"], "point_quantile": 0.5,
        "history_steps": spec["history_steps"], "horizon_steps": horizon,
        "first_scored_utc": str(predictions.index[0]), "last_scored_utc": str(predictions.index[-1]),
        "history_weather_fields": spec["history_weather_fields"], "arms": spec["arms"],
        "runtime": metadata,
    }
    (args.output / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
