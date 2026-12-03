"""Paired, sequential PV replay with independently simulated branches."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import tempfile
from pathlib import Path
from statistics import fmean

from .case_retrieval import pearson
from .llm_client import STAGES
from .world_state import curve_values, prose, require, snapshot, window_standards
from .worldbook import experience_index, recent, record_experiences, revised_book


def load(path):
    return json.loads(path.read_text())


def publish(path, obj):
    if path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf8", delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def forecast(client, window, arm, history, future, previous, book, memory_size):
    origin = window["forecast_origin"]
    book = {**book, "standards": window_standards(book["standards"], history)}
    trace = {}
    def invoke(stage, data):
        trace[stage] = client.call(stage, data)
        return trace[stage]["result"]

    understanding = invoke(STAGES[0], {"预测原点":origin, "上一个状态快照":previous, "历史观测":history,
                         "表征规范":book["standards"],"机制库":book["mechanisms"]})
    book = revised_book(book, understanding["mechanism_updates"], window["history_start"], origin)
    cards = {m["mechanism_id"]:m for m in book["mechanisms"]}
    current = snapshot(understanding["current_world_state"], window, arm, cards)
    shared = {"当前状态快照":current, "历史观测":history, "预测窗口情境":future,
              "表征规范":book["standards"]}
    hypotheses = invoke(STAGES[1], {**shared, "机制库":book["mechanisms"],
                                   "已有想象经验":recent(book,"context_imagination",memory_size,
                                                         client.experience_case_scores)})["hypotheses"]
    require(isinstance(hypotheses,list) and 1 <= len(hypotheses) <= 3, "应有一至三条假设")
    for i,h in enumerate(hypotheses,1):
        require(h["hypothesis_id"] == f"H{i}" and type(h["confidence"]) in (float,int) and 0 <= h["confidence"] <= 1,
                "假设编号或置信度无效")
        require(isinstance(h["mechanism_ids"],list) and all(ref in cards for ref in h["mechanism_ids"]) and
                all(prose(h[k]) for k in ("context_assumption","mechanism_assumption","consequence")), "假设不完整")

    def simulate(h):
        return client.call(STAGES[2], {**shared, "本分支假设":h, "对应机制":[cards[k] for k in h["mechanism_ids"]]})
    horizon = len(future["rows"])
    with ThreadPoolExecutor(max_workers=len(hypotheses)) as pool:
        trace[STAGES[2]] = list(pool.map(simulate, hypotheses))
    branches = []
    indexed_branches = []
    for h,call in zip(hypotheses,trace[STAGES[2]]):
        result = call["result"]
        values = curve_values(result["predicted_values"], horizon)
        require(prose(result["simulation_process"]), "缺少分支推演说明")
        branch = {**result, "hypothesis_id": h["hypothesis_id"]}
        indexed_branches.append(branch)
        branches.append({**branch, "predicted_values": values})
    decision = invoke(STAGES[3], {**shared, "全部假设":hypotheses,"分支推演":indexed_branches,"机制库":book["mechanisms"],
                                 "已有决策经验":recent(book,"simulation_decision",memory_size,
                                                        client.experience_case_scores)})
    decision = {**decision, "final_prediction": curve_values(decision["final_prediction"], horizon)}
    require(all(prose(decision[k]) for k in ("decision_reason","final_simulation_process")), "缺少最终决策说明")
    return {"window":window, "state":current,"hypotheses":hypotheses,"branches":branches,"decision":decision,
            "worldbook_at_prediction":book, "calls":trace}


def settle(client, record, history, future, actual, forecast_path):
    window = record["window"]
    book = record["worldbook_at_prediction"]
    gt = [row[1] for row in actual["rows"]]
    curves = {b["hypothesis_id"]:b["predicted_values"] for b in record["branches"]}
    curves["final"] = record["decision"]["final_prediction"]
    errors = {k:fmean(abs(x-y) for x,y in zip(v,gt,strict=True)) for k,v in curves.items()}
    reveal_label = "揭晓的实发功率" if len(actual["columns"]) == 2 else "揭晓的功率及归档天气"
    call = client.call(STAGES[4], {"历史观测":history,"发布时可见的未来情境":future,"表征规范":book["standards"],"当时状态":record["state"], "全部假设":record["hypotheses"],
                                  "分支推演":record["branches"],"最终决策":record["decision"],"机制库":book["mechanisms"],
                                  "已有经验索引":experience_index(book),reveal_label:actual,"各轨迹MAE":errors})
    result = call["result"]
    require(prose(result["feedback_analysis"]) and isinstance(result["experience_updates"],list), "缺少反馈或经验列表")
    after = revised_book(book, result["mechanism_updates"], window["target_start"], window["target_end"])
    record_experiences(after,result["experience_updates"],record["state"],window,forecast_path)
    return {"actual":actual, "mae":errors, "call":call, "worldbook_after":after}


def run_arm(data, client, folder, arm, count, seeds, memory_size, manifest):
    require(1 <= count <= len(data.windows), "窗口数超出实验清单")
    folder.mkdir(parents=True,exist_ok=True)
    with (folder / f".{arm}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = folder / f"{arm}_manifest.json"
        if manifest_path.exists():
            require(load(manifest_path) == manifest, "运行配置变化，请使用新的 run-id")
        else:
            publish(manifest_path, manifest)
        previous,book = None,seeds
        retrieve = manifest.get("case_retrieval") == "pearson_history_v1"
        settled_histories = []
        for i,window in enumerate(data.windows[:count],1):
            path = folder / f"window_{i:03d}"
            path.mkdir(exist_ok=True)
            client.response_dir = (arm, path / "model_responses")
            hist,future = data.inputs(window,arm)
            client.mechanism_case_scores = client.experience_case_scores = None
            if retrieve:
                observed = [row[1] for row in hist["rows"]]
                ranked = [(old, pearson(observed, values)) for old, values in settled_histories
                          if old["target_end"] <= window["forecast_origin"]]
                client.experience_case_scores = {old["window_id"]: score for old, score in ranked}
                client.mechanism_case_scores = {old["target_start"][:10]: score for old, score in ranked}
            pred,feedback = path / f"{arm}_prediction.json",path / f"{arm}_feedback.json"
            if pred.exists():
                record = load(pred)
            else:
                record = forecast(client,window,arm,hist,future,previous,book,memory_size)
                publish(pred,record)
            if feedback.exists():
                final = load(feedback)
            else:
                final = settle(client,record,hist,future,data.reveal(window, arm),str(pred.relative_to(folder)))
                publish(feedback,final)
            previous,book = record["state"],final["worldbook_after"]
            if retrieve:
                settled_histories.append((window, observed))
