"""Export DreamCast run archives to the static viewer. Uses Python's standard library."""
import argparse
import csv
import hashlib
import json
import re
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = ["stage1_understanding", "stage2_imagination", "stage2_simulation", "stage3_decision", "stage3_feedback"]
STAGE_NAMES = ["世界理解", "提出假设", "独立推演", "自主决策", "到期反馈"]
STAGE_CODES = ["1", "2.1", "2.2", "3.1", "3.2"]
PV_EVENT_FIELDS = ("station_precipitation_any", "high_dust_proxy", "persistent_snow_proxy", "icing_risk_score")


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else default


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temp.replace(path)


def archived_matrix(call, heading):
    """Read the matrix actually sent to the model, with or without step."""
    for message in (call or {}).get("messages", []):
        if message["role"] != "user":
            continue
        for section in message["content"].split("\n\n"):
            lines = section.splitlines()
            if len(lines) < 2 or lines[0] != heading:
                continue
            columns = [col.strip() for col in lines[1].split("|")]
            rows = [[cell.strip() for cell in line.split("|")] for line in lines[2:]]
            return {key: list(values) for key, values in zip(columns, zip(*rows))}
    return {}


def numbers(values):
    result = []
    for value in values:
        try:
            number = float(value)
            result.append(number if isfinite(number) else None)
        except (TypeError, ValueError):
            result.append(None)
    return result


def pv_event_data(config, data_root):
    """Load only the official PV event indicators for retrospective inspection."""
    if config.get("dataset") != "iFLYTEK-PV":
        return {}
    source = data_root / config["data_csv"]
    if not source.is_file():
        return {}
    if hashlib.sha256(source.read_bytes()).hexdigest() != config["csv_sha256"]:
        raise ValueError("PV event data must use the same dataset revision as the experiment")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        return {
            row[config["time_field"]].replace("/", "-"): numbers(row[field] for field in PV_EVENT_FIELDS)
            for row in csv.DictReader(stream)
        }


def sample(folder, arm, window, failures, stats, target, weather_fields, event_data, decision_stage=True):
    pred = read(folder / f"{arm}_prediction.json", {})
    feedback = read(folder / f"{arm}_feedback.json", {})
    calls = {**pred.get("calls", {}), STAGES[-1]: feedback.get("call")}
    has_decision = decision_stage and "final_prediction" not in pred
    stages = {key: {"name":name, "code":"3" if key == STAGES[-1] and not has_decision else code,
                    "calls": [], "failures": [], "unmatched": []}
              for key, name, code in zip(STAGES, STAGE_NAMES, STAGE_CODES)
              if key != "stage3_decision" or has_decision}
    raws = {}
    for f in sorted((folder / "model_responses").glob(f"{arm}_*.json")):
        raw = read(f)
        stage = next((s for s in stages if f.name.startswith(f"{arm}_{s}_")), None)
        if stage:
            raws[f.name] = (stage, raw)
    for e in failures:
        stage = stages.get(e["stage"])
        if stage is None:
            continue
        _, raw = raws.pop(Path(e.get("raw_path") or "").name, (None, {}))
        stage["failures"].append({
            "kind": "接口错误" if "status" in e else "输出校验失败",
            "reason": f"HTTP {e['status']} · {e.get('detail','')}" if "status" in e else e.get("error"),
            "time": e.get("time"), "id": e.get("response_id"), "raw": raw.get("content", e.get("raw_content")),
            "finish": raw.get("finish_reason"), "usage": raw.get("usage") or e.get("usage")})
    for filename, (s, r) in list(raws.items()):
        if "validation_error" in r:
            stages[s]["failures"].append({"kind": "输出校验失败", "reason": r["validation_error"], "raw": r.get("content"),
                                          "id": r.get("id"), "finish": r.get("finish_reason"), "usage": r.get("usage")})
            del raws[filename]
    for s, call_list in calls.items():
        if s not in stages or not call_list:
            continue
        for i, c in enumerate(call_list if isinstance(call_list, list) else [call_list]):
            branch = pred["branches"][i]["hypothesis_id"] if s == STAGES[2] else ""
            matched = None
            for filename, (raw_stage, raw) in raws.items():
                if s != raw_stage:
                    continue
                content = (raw.get("content") or "").strip().removeprefix("<answer>").removesuffix("</answer>")
                try:
                    if json.loads(content) == c["result"]:
                        matched = filename
                        break
                except ValueError:
                    continue
            raw = raws.pop(matched)[1] if matched else {}
            stages[s]["calls"].append({"branch": branch, "messages": c["messages"],
                                       "answer": raw.get("content") if matched else json.dumps(c["result"], ensure_ascii=False, indent=2),
                                       "verbatim": bool(matched)})
    for filename, (s, r) in raws.items():
        stages[s]["unmatched"].append({"file":filename, "raw":r.get("content"), "finish":r.get("finish_reason")})
    history = archived_matrix(calls.get(STAGES[0]), "历史观测")
    future = archived_matrix(calls.get(STAGES[1]), "预测窗口情境")
    history_times = history.get("time", [])
    future_times = future.get("time", [])
    actual = feedback.get("actual", {})
    actual_columns = {key: list(values) for key, values in zip(actual.get("columns", []), zip(*actual.get("rows", [])))}
    revealed = {
        key: dict(zip(actual_columns.get("time", []), values))
        for key, values in actual_columns.items() if key in weather_fields and key not in future
    }
    series = [{
        "field": field,
        "history": numbers(history.get(field, [])),
        "provided": numbers(future.get(field, [])),
        "revealed": numbers(revealed[field].get(stamp) for stamp in future_times) if field in revealed else [],
    } for field in weather_fields if field in history or field in future or field in revealed]
    missing_event_row = [None] * len(PV_EVENT_FIELDS)
    event_rows = [event_data.get(stamp, missing_event_row) for stamp in history_times + future_times] if event_data else []
    events = {key: list(values) for key, values in zip(PV_EVENT_FIELDS, zip(*event_rows))}
    return {"history": list(zip(history_times, numbers(history.get(target, [])))),
            "forecast_times": future_times, "context": {"series": series, "events": events},
            "window": pred.get("window", window), "arm":arm, "stages":list(stages.values()), "stats":stats,
            "actual":actual.get("rows", []), "mae":feedback.get("mae", {}),
            "final":pred.get("final_prediction", pred.get("decision", {}).get("final_prediction", [])),
            "branches":pred.get("branches", []),
            "books":{"prediction":pred.get("worldbook_at_prediction"), "feedback":feedback.get("worldbook_after")}}


def export(root, dest, data_root):
    catalog = []
    event_sources = {}
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        manifests = {p.name.removesuffix("_manifest.json"):read(p) for p in sorted(run.glob("*_manifest.json"))}
        if not manifests:
            continue
        manifest = next(iter(manifests.values()))
        conf = manifest["experiment"]
        source_key = (conf.get("dataset"), conf.get("data_csv"), conf.get("csv_sha256"))
        if source_key not in event_sources:
            event_sources[source_key] = pv_event_data(conf, data_root)
        event_data = event_sources[source_key]
        errors_file = run / "errors.jsonl"
        errors = [json.loads(l) for l in errors_file.read_text().splitlines() if l.strip()] if errors_file.exists() else []
        stats_file = run / "sample_usage.csv"
        stats = {}
        if stats_file.exists():
            with stats_file.open() as f:
                stats = {(r["arm"], r["window"]):r for r in csv.DictReader(f)}
        experiment = {"name":run.name, "model":manifest.get("model"), "dataset":conf.get("dataset"), "target":conf.get("target"),
                      "frequency": conf.get("frequency_minutes"), "arms":conf.get("arms", {}), "samples":[]}
        for folder in sorted(run.glob("window_*")):
            if not re.fullmatch(r"window_\d+", folder.name):
                continue
            index = int(folder.name.split("_")[-1])-1
            for arm, m in manifests.items():
                if not (folder / f"{arm}_prediction.json").exists() and not any((folder/"model_responses").glob(f"{arm}_*.json")):
                    continue
                window = m["windows"][index]
                key = window["window_id"]
                arm_config = m["experiment"]
                item = sample(folder, arm, window, [e for e in errors if e["arm"] == arm and e["window"] == key],
                              stats.get((arm, key), {}), arm_config["target"], arm_config.get("history_weather_fields", []),
                              event_data, decision_stage=m.get("decision_stage", True))
                path = Path(run.name) / f"{folder.name}_{arm}.json"
                write(dest/path, item)
                experiment["samples"].append({"window":key,"arm":arm,"date":window["target_start"].split()[0],"file":path.as_posix(),
                                              "errors":sum(len(s["failures"]) for s in item["stages"])})
        if experiment["samples"]:
            catalog.append(experiment)
    write(dest / "index.json", catalog)
    return catalog


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--outputs", type=Path, default=HERE.parent/"outputs")
    cli.add_argument("--data-root", type=Path, default=HERE.parent)
    args = cli.parse_args()
    runs = export(args.outputs, HERE/"dist/data", args.data_root)
    dist = HERE / "dist"
    files = ["index.json", *(s["file"] for r in runs for s in r["samples"])]
    embedded = {name: read(dist/"data"/name) for name in files}
    # Escape HTML parser delimiters, including those in verbatim model replies.
    js_data = json.dumps(embedded, ensure_ascii=False).replace("<", r"\u003c")
    html = (dist/"index.html").read_text().replace('<link rel="stylesheet" href="style.css">',
                                                    "<style>"+(dist/"style.css").read_text()+"</style>")
    script = "<script>window.EMBEDDED_ARCHIVE="+js_data+";</script><script>"+(dist/"viewer.js").read_text()+"</script>"
    (HERE/"轨迹分析.html").write_text(html.replace('<script src="viewer.js" defer></script>', script), encoding="utf8")
    print(f"{len(runs)} experiments, {sum(len(r['samples']) for r in runs)} traces")
