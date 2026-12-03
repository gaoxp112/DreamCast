"""PV world-state contract. Numeric features and snapshot metadata come from the replay."""
from math import isfinite
from statistics import fmean

def require(ok, message):
    if not ok:
        raise ValueError(message)


def prose(value):
    return isinstance(value, str) and bool(value.strip())


def candidate_period(values):
    center = fmean(values)
    x = [v - center for v in values]
    energy = sum(v * v for v in x)
    if not energy or len(x) < 4:
        return None
    limit = len(x) // 2
    acf = [sum(a * b for a, b in zip(x, x[k:])) / energy for k in range(limit + 2)]
    peaks = [k for k in range(2, limit + 1)
             if acf[k] > max(0, acf[k-1], acf[k+1])]
    return max(peaks, key=acf.__getitem__, default=None)


def period_slopes(times, values, periods):
    hours = [int(t[11:13]) + int(t[14:16]) / 60 for t in times]
    slopes = {}
    for start, stop in periods:
        pairs = [(h, v) for h, v in zip(hours, values) if start <= h < stop]
        center = fmean(h for h, _ in pairs)
        slopes[f"{start:02d}:00–{stop:02d}:00"] = (
            sum((h-center)*v for h,v in pairs) / sum((h-center)**2 for h,_ in pairs))
    return slopes


def window_standards(standards, history):
    """Populate the current window's K1 from observed rows only."""
    features = standards["feature_definitions"]
    if not features:
        return {**standards, "feature_definitions": []}

    columns = dict(zip(history["columns"], zip(*history["rows"])))
    times = columns["time"]
    power = columns["real_power"]
    radiation = columns["shortwave_radiation_fused"]
    changes = [after - before for before, after in zip(power, power[1:])]
    peak = max(power)
    event = max(range(len(changes)), key=lambda i: abs(changes[i]))
    values = {
        "mean_power": fmean(power),
        "peak_power": peak,
        "peak_time": times[power.index(peak)],
        "power_step_variability": fmean(map(abs, changes)),
        "largest_power_change_15min": {
            "begin_time": times[event],
            "end_time": times[event + 1],
            "change": changes[event],
        },
        "power_trend_by_period": period_slopes(times, power, [(6, 10), (10, 14), (14, 18)]),
        "power_roughness_15min": fmean(abs(b - a) for a, b in zip(changes, changes[1:])),
        "candidate_period_steps": candidate_period(power),
        "mean_shortwave_radiation": fmean(radiation),
        "mean_station_direct_radiation": fmean(columns["station_direct_radiation_fused"]),
        "mean_sunshine_duration": fmean(columns["sunshine_duration_fused"]),
        "mean_high_cloud_cover": fmean(columns["cloud_cover_high_fused"]),
        "shortwave_change_at_largest_power_change": radiation[event + 1] - radiation[event],
    }
    return {**standards, "feature_definitions": [
        {**feature, "current_window_value": values[feature["name"]]} for feature in features
    ]}


def snapshot(reply, window, arm, mechanism_ids):
    observed = reply["observed_state"]
    require(prose(observed["context_description"]), "缺少可观测情境")
    phenomena = observed["features"]
    require(isinstance(phenomena, list), "可观测现象应为数组")
    for item in phenomena:
        require(isinstance(item, dict) and set(item) == {"name", "description"}
                and prose(item["name"]) and prose(item["description"]), "每个现象须包含非空的名称和观测描述")
    inferred = reply["inferred_state"]
    require(isinstance(inferred["latent_states"], list) and all(map(prose, inferred["latent_states"])), "潜在状态应为文字列表")
    require(isinstance(inferred["mechanism_effects"], list), "缺少机制作用列表")
    for effect in inferred["mechanism_effects"]:
        require(effect["mechanism_id"] in mechanism_ids and prose(effect["effect"]), "机制引用或作用描述无效")
        require(prose(effect.get("evidence")), "机制作用需要填写本窗口的观测依据")
    return {"state_id": f"{arm}-{window['window_id']}",
            "end_time": window["forecast_origin"],
            "observed_state": {"features": phenomena,
                               "context_description": observed["context_description"]},
            "inferred_state": {"latent_states": inferred["latent_states"], "mechanism_effects": inferred["mechanism_effects"]}}


def curve_values(points, horizon):
    require(isinstance(points, list) and len(points) == horizon, f"功率轨迹必须有 {horizon} 个预测点")
    values = []
    for step, point in enumerate(points):
        require(isinstance(point, list) and len(point) == 2, "每个预测点应为 [step, value]")
        index, value = point
        require(type(index) is int and index == step, f"预测序号应为 {step}")
        require(type(value) in (int, float) and isfinite(value), f"序号 {step} 的预测值必须为有限数值")
        values.append(value)
    return values
