from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from dreamcast.data_loader import PVData
from dreamcast.llm_client import Client, STAGES
from dreamcast.workflow import forecast, run_arm
from dreamcast.world_state import curve_values
from dreamcast.worldbook import initial_book, revised_book, record_experiences

ROOT = Path(__file__).resolve().parents[1]


class PVReplayTest(unittest.TestCase):
    def test_forecast_rejects_missing_or_multiple_hypotheses(self):
        class InvalidHypotheses(Client):
            def __init__(self, count, identifier="H1"):
                super().__init__(ROOT / "prompts")
                self.count, self.identifier = count, identifier
                self.called = []

            def call(self, stage, inputs):
                self.called.append(stage)
                call = super().call(stage, inputs)
                if stage == "stage2_imagination":
                    hypothesis = call["result"]["hypotheses"][0]
                    call["result"]["hypotheses"] = [
                        dict(hypothesis, hypothesis_id=self.identifier if i == 0 else f"H{i+1}")
                        for i in range(self.count)]
                return call

        data = PVData(yaml.safe_load((ROOT / "config.yaml").read_text())["experiment"], ROOT)
        window = data.windows[0]
        history, future = data.inputs(window, "A")
        for count, identifier in [(0, "H1"), (2, "H1"), (3, "H1"), (1, "H2")]:
            with self.subTest(count=count, identifier=identifier):
                client = InvalidHypotheses(count, identifier)
                with self.assertRaises(ValueError):
                    forecast(client, window, "A", history, future, None,
                             initial_book(ROOT / "worldbook"), 3)
                self.assertEqual(client.called, ["stage1_understanding", "stage2_imagination"])

    def test_forecast_indices(self):
        self.assertEqual(curve_values([[0, -0.1], [1, 0]], 2), [-0.1, 0])
        for points in ([[0, 1]], [[0, 1], [0, 2]], [[1, 1], [0, 2]],
                       [[0, 1], [2, 2]], [[False, 1], [1, 2]], [1, 2],
                       [[0, 1], [1, float("inf")]]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                curve_values(points, 2)

    def test_two_experiences_share_a_case_and_can_skip_next_window(self):
        book = initial_book(ROOT / "worldbook")
        state, window = {"state_id":"A-W01"}, {"window_id":"W01"}
        path = "window_001/A_prediction.json"
        entry = {"experience_id":"E_001","action":"add","category":"context_imagination",
                 "outcome_feedback":"本窗反馈","experience_summary":"可复用经验"}
        other = dict(entry, experience_id="E_002", category="simulation_decision")
        record_experiences(book,[entry,other],state,window,path)
        self.assertEqual([e["cases"][0]["process_record"] for e in book["experiences"]], [path,path])
        before = deepcopy(book)
        record_experiences(book,[],state,{"window_id":"W02"},path)
        self.assertEqual(revised_book(book,[],None,None),before)
        with self.assertRaises(ValueError):
            record_experiences(book,[entry],state,window,path)
        with self.assertRaises(ValueError):
            record_experiences(book,[dict(entry,experience_id="unknown",action="revise")],state,window,path)
        self.assertEqual(book,before)

    def test_updates_are_replayed_once_and_arms_are_isolated(self):
        class SeedMechanism(Client):
            def __init__(self, prompt_dir):
                super().__init__(prompt_dir)
                self.called = []

            def call(self, stage, inputs):
                self.called.append(stage)
                call = super().call(stage, inputs)
                if stage == STAGES[0]:
                    rows = inputs["历史观测"]["rows"]
                    # An unsolicited update in the old reply format cannot change K1.
                    call["result"]["representation_updates"] = [{
                        "kind": "classification_rules",
                        "entry": {"name": "test_rule", "scope": "测试", "conditions": "测试"}
                    }]
                    entry = {"action":"revise" if inputs["机制库"] else "add","mechanism_id":"M_001","name":"示例","category":"context_response","conditions":"测试",
                             "observable_behavior":"测试外部表现","latent_principle":"测试潜在原理","evidence":[{"begin_time":rows[0][0],
                             "end_time":rows[-1][0],"type":"inconclusive","description":"测试示例"}]}
                    call["result"]["mechanism_updates"].append(entry)
                    call["result"]["current_world_state"]["inferred_state"]["mechanism_effects"].append({
                        "mechanism_id": "M_001", "effect": "测试作用",
                        "evidence": f"截至 {rows[-1][0]}，末次功率读数为 {rows[-1][1]}。"
                    })
                return call

        data = PVData(yaml.safe_load((ROOT / "config.yaml").read_text())["experiment"], ROOT)
        client = SeedMechanism(ROOT / "prompts")
        seeds = initial_book(ROOT / "worldbook")
        with TemporaryDirectory() as tmp:
            for arm in ("A","B"):
                path = Path(tmp)
                run_arm(data,client,path,arm,2,seeds,3,{"arm":arm})
                p1,p2 = [json.loads((path/f"window_{i:03}/{arm}_prediction.json").read_text()) for i in (1,2)]
                for window, prediction in zip(data.windows, (p1, p2)):
                    self.assertEqual([h["hypothesis_id"] for h in prediction["hypotheses"]], ["H1"])
                    self.assertEqual([b["hypothesis_id"] for b in prediction["branches"]], ["H1"])
                    self.assertEqual(list(prediction["calls"]),
                                     ["stage1_understanding", "stage2_imagination", "stage2_simulation"])
                    self.assertNotIn("decision", prediction)
                    simulation, = prediction["calls"]["stage2_simulation"]
                    self.assertEqual(prediction["final_prediction"], prediction["branches"][0]["predicted_values"])
                    self.assertEqual(prediction["final_prediction"],
                                     [point[1] for point in simulation["result"]["predicted_values"]])
                    self.assertEqual(len(prediction["final_prediction"]), 96)
                    standards = prediction["worldbook_at_prediction"]["standards"]
                    template = deepcopy(standards)
                    features = {feature["name"]: feature for feature in template["feature_definitions"]}
                    history, _ = data.inputs(window, arm)
                    self.assertEqual(features["peak_power"]["current_window_value"], max(row[1] for row in history["rows"]))
                    for feature in features.values():
                        self.assertIsInstance(feature["calculation"], str)
                        feature["current_window_value"] = None
                    self.assertEqual(template, seeds["standards"])
                    prompt = prediction["calls"][STAGES[0]]["messages"][1]["content"]
                    supplied = json.loads(prompt.split("表征规范\n", 1)[1].split("\n\n", 1)[0])
                    self.assertEqual(supplied, standards)
                    self.assertEqual(features["peak_power"]["training_reference"], {"p25": 19.3025, "p75": 25.11})
                    self.assertNotIn("\n计算特征\n", prompt)
                self.assertEqual(set(p2["state"]), {"state_id", "end_time", "observed_state", "inferred_state"})
                phenomena = p2["state"]["observed_state"]["features"]
                self.assertEqual(phenomena, p2["calls"][STAGES[0]]["result"]["current_world_state"]["observed_state"]["features"])
                self.assertEqual(len(phenomena), 1)
                self.assertEqual(set(phenomena[0]), {"name", "description"})
                self.assertTrue(phenomena[0]["description"].strip())
                msg = p2["calls"][STAGES[0]]["messages"][1]["content"]
                inherited, _ = json.JSONDecoder().raw_decode(msg.split("上一个状态快照\n",1)[1])
                self.assertEqual(inherited, p1["state"])
                self.assertIn("末次功率读数", inherited["inferred_state"]["mechanism_effects"][0]["evidence"])
                self.assertEqual(len(p2["worldbook_at_prediction"]["mechanisms"][0]["evidence"]),2)
                self.assertEqual(len(p2["worldbook_at_prediction"]["experiences"]),1)
                for stage in STAGES[1:3]:
                    calls = p1["calls"][stage]
                    for call in calls if isinstance(calls,list) else [calls]:
                        future = call["messages"][1]["content"].split("预测窗口情境\n",1)[1].split("\n\n",1)[0].splitlines()
                        self.assertEqual(len(future),97)
                        expected_columns = ["step", "time", *data.spec["arms"][arm]["future_weather_fields"]]
                        self.assertEqual(future[0].split(" | "), expected_columns)
                        self.assertTrue(all(len(row.split(" | ")) == len(expected_columns) for row in future))
                        self.assertEqual([row.split(" | ")[0] for row in future],
                                         ["step", *map(str, range(96))])
                feedback = json.loads((path/f"window_002/{arm}_feedback.json").read_text())
                history, future = data.inputs(data.windows[1], arm)
                def expected_matrix(table):
                    lines = ["step | " + " | ".join(table["columns"])]
                    lines.extend(f"{step} | " + " | ".join(map(str, row))
                                 for step, row in enumerate(table["rows"]))
                    return "\n".join(lines)

                expected = expected_matrix(history)
                for calls in [*p2["calls"].values(), feedback["call"]]:
                    for call in calls if isinstance(calls, list) else [calls]:
                        content = call["messages"][1]["content"]
                        self.assertEqual(content.split("历史观测\n", 1)[1].split("\n\n", 1)[0], expected)
                for calls in [*(p2["calls"][stage] for stage in STAGES[1:3]), feedback["call"]]:
                    for call in calls if isinstance(calls, list) else [calls]:
                        content = call["messages"][1]["content"]
                        reference = content.split("表征规范\n", 1)[1].split("\n\n", 1)[0]
                        supplied = json.loads(reference)["feature_definitions"]
                        expected_features = p2["worldbook_at_prediction"]["standards"]["feature_definitions"]
                        self.assertEqual(supplied, [
                            {k: v for k, v in feature.items() if k != "calculation"}
                            for feature in expected_features
                        ])
                self.assertEqual(feedback["worldbook_after"]["standards"], p2["worldbook_at_prediction"]["standards"])
                actual = feedback["actual"]
                self.assertEqual(actual["columns"], ["time", "real_power"] if arm == "A" else history["columns"])
                self.assertEqual(len(actual["rows"]), 96)
                label = "揭晓的实发功率" if arm == "A" else "揭晓的功率及归档天气"
                matrix = expected_matrix(actual)
                self.assertIn("发布时可见的未来情境\n" + expected_matrix(future) + "\n\n",
                              feedback["call"]["messages"][1]["content"])
                self.assertIn(label + "\n" + matrix + "\n\n", feedback["call"]["messages"][1]["content"])
                exp, = feedback["worldbook_after"]["experiences"]
                self.assertEqual(feedback["mae"]["H1"], feedback["mae"]["final"])
                simulation_prompt = p2["calls"]["stage2_simulation"][0]["messages"][1]["content"]
                supplied_experiences = json.loads(simulation_prompt.split("已有推演经验\n", 1)[1].split("\n\n", 1)[0])
                self.assertEqual([entry["experience_id"] for entry in supplied_experiences], ["E_001"])
                self.assertEqual(exp["experience_id"], "E_001")
                self.assertEqual([c["window_id"] for c in exp["cases"]], ["W01", "W02"])
                self.assertEqual([c["process_record"] for c in exp["cases"]],
                                 [f"window_{n:03}/{arm}_prediction.json" for n in (1,2)])
                before = (path/f"window_002/{arm}_feedback.json").read_bytes()
                calls_before_resume = list(client.called)
                run_arm(data,client,path,arm,2,seeds,3,{"arm":arm})
                self.assertEqual(client.called, calls_before_resume)
                self.assertEqual(before,(path/f"window_002/{arm}_feedback.json").read_bytes())
                book = p2["worldbook_at_prediction"]
                card = book["mechanisms"][0]
                update = dict(card, action="revise", evidence=[card["evidence"][-1]])
                w = data.windows[1]
                revised = revised_book(book,[update],w["history_start"],w["forecast_origin"])
                self.assertEqual(revised,book)
            self.assertEqual(seeds["mechanisms"],[])
            self.assertEqual(seeds["experiences"],[])
            self.assertEqual(client.called, ["stage1_understanding", "stage2_imagination",
                                             "stage2_simulation", "stage3_feedback"] * 4)
