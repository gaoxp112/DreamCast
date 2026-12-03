"""JSON worldbook. The caller checkpoints each version alongside the forecast or feedback."""
import json
from copy import deepcopy
from datetime import datetime

from .case_retrieval import top_cases
from .data_loader import TIME_FORMAT
from .world_state import prose, require

CATEGORIES = {"endogenous_evolution", "context_response", "mechanism_interaction"}
EXPERIENCES = {"context_imagination", "simulation_decision"}


def initial_book(directory):
    def load(name):
        return json.loads((directory / (name + ".json")).read_text())
    return {"standards": load("representation_standards"), "mechanisms": load("world_mechanisms"),
            "experiences": load("experiences")}


def check_action(item, key, existing, seen):
    identifier = item[key]
    require(prose(identifier) and identifier not in seen, "一次提交中条目标识须唯一")
    expected = "revise" if identifier in existing else "add"
    require(item.get("action") == expected, f"{identifier} 的更新操作必须为 {expected}")
    seen.add(identifier)


def revised_book(book, mechanism_updates, first, last):
    updated = deepcopy(book)
    cards = updated["mechanisms"]
    existing_ids = {card["mechanism_id"] for card in cards}
    seen = set()
    for item in mechanism_updates:
        check_action(item, "mechanism_id", existing_ids, seen)
        require(item["category"] in CATEGORIES and all(prose(item[k]) for k in
                ("mechanism_id","name","conditions","observable_behavior","latent_principle")), "机制字段无效")
        require(isinstance(item["evidence"], list), "机制证据应为数组")
        old = next((m for m in cards if m["mechanism_id"] == item["mechanism_id"]), None)
        evidence = {e["begin_time"][:10]: e for e in old["evidence"]} if old else {}
        for e in item["evidence"]:
            start, end = (datetime.strptime(e[k], TIME_FORMAT) for k in ("begin_time","end_time"))
            require(datetime.fromisoformat(first) <= start <= end <= datetime.fromisoformat(last)
                    and e["type"] in ("support","counterexample","inconclusive") and prose(e["description"]),
                    "新证据需要对应本次已观测时段")
            # For the daily PV experiment one observed day contributes at most one case per mechanism.
            evidence[e["begin_time"][:10]] = e
        card = {k: item[k] for k in ("mechanism_id","name","category","conditions","observable_behavior","latent_principle")}
        card["evidence"] = list(evidence.values())
        if old is None:
            cards.append(card)
        else:
            cards[cards.index(old)] = card
    return updated


def experience_index(book):
    return [{key: entry[key] for key in ("experience_id", "category", "experience_summary")}
            for entry in book["experiences"]]


def recent(book, category, count, case_scores=None):
    entries = [entry for entry in experience_index(book) if entry["category"] == category]
    selected = entries[-count:] if count else []
    if case_scores is None:
        return selected
    cases_by_id = {entry["experience_id"]: entry["cases"] for entry in book["experiences"]}
    for entry in selected:
        similar = top_cases(cases_by_id[entry["experience_id"]], case_scores,
                            lambda case: case["window_id"], lambda case: case["window_id"])
        if similar:
            entry["cases"] = similar
    return selected


def record_experiences(book, entries, state, window, forecast_path):
    # Dict order tracks last revision, including updates to older entries.
    indexed = {entry["experience_id"]: entry for entry in book["experiences"]}
    seen = set()
    for item in entries:
        check_action(item, "experience_id", indexed, seen)
        identifier = item["experience_id"]
        kind = item["category"]
        require(kind in EXPERIENCES and prose(item["outcome_feedback"]) and prose(item["experience_summary"]),
                "经验需要类别、反馈和可复用总结")
        old = indexed.pop(identifier, None)
        require(old is None or old["category"] == kind, "修订经验时应沿用原类别")
        cases = list(old["cases"]) if old else []
        case = {"window_id": window["window_id"], "current_state": state["state_id"],
                "process_record": forecast_path, "outcome_feedback": item["outcome_feedback"]}
        cases = [c for c in cases if c["window_id"] != case["window_id"]]
        indexed[identifier] = {"experience_id": identifier, "category": kind,
                               "experience_summary": item["experience_summary"], "cases": [*cases, case]}
    book["experiences"] = list(indexed.values())
