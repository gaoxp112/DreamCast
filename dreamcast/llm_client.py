"""Chinese prompts with numeric observations rendered as matrices."""
import json
from operator import itemgetter
from pathlib import Path
from time import monotonic
from uuid import uuid4

import os
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .case_retrieval import top_cases

SYSTEM = ("你在为光伏电站建立用于预测的世界模型。"
          "DreamCast 先根据历史观测建立当前世界状态，再提出未来假设并分别推演，综合各分支作出预测；真实结果揭晓后复盘预测，更新机制与经验。"
          "世界状态表示 end_time 所示时刻的可观测运行情况和可能存在的内部物理或社会状态。涉及具体观测或推演时段时，沿用矩阵时钟，时间戳统一写成 YYYY-MM-DD HH:MM，例如 2024-09-08 23:45。"
          "机制是目标变量自身的变化规律以及多元情境信息对目标变量的复杂作用机理。"
          "只输出本阶段要求的字段。字段表中标为‘是’的字段按示例层级填写；标为‘否’的字段由程序提供或补齐，请从回复中省略。"
          "用中文简述依据和作用，区分观测、假设和推断。数据每 15 分钟一个点，光伏的昼夜周期为 24 小时（96 步）。历史矩阵和未来矩阵各自按时间顺序从 step 0 编到 95，预测值的 step 对应未来矩阵的同序号。"
          "real_power 为实际功率，沿用原始尺度，可出现小幅负值。station_direct_radiation_fused 为三站水平面直接辐射的代表值，"
          "diffuse_radiation_fused、direct_normal_irradiance_fused 和 shortwave_radiation_fused 分别为散射短波辐照（DHI）、"
          "法向直射辐照（DNI）和总短波辐射（GHI），三列的单位均为 W/m²。sunshine_duration_fused 为过去一小时的日照时长。"
          "cloud_cover_high_fused、cloud_cover_mid_fused 和 cloud_cover_fused 分别为高云、中云和总云量。"
          "relative_humidity_2m_fused 和 temperature_2m_fused 分别为 2 米相对湿度和气温，沿用数据原始尺度。"
          "外部事件指标中，station_precipitation_any 表示三站至少一站有降水，high_dust_proxy 表示高沙尘代理，"
          "persistent_snow_proxy 表示雪深超过 0.01 m 的持续积雪代理，前三项 1 表示触发、0 表示未触发。"
          "icing_risk_score 是满足结冰相关条件的比例，范围为 0–1，不能据此认定设备已经结冰。"
          "未来矩阵中没有情境列时，未来天气和事件未知。")
STAGES = ("stage1_understanding", "stage2_imagination", "stage2_simulation", "stage3_decision", "stage3_feedback")


def render_standards(standards, include_calculation):
    if not include_calculation:
        standards = {**standards, "feature_definitions": [
            {key: value for key, value in feature.items() if key != "calculation"}
            for feature in standards["feature_definitions"]
        ]}
    return json.dumps(standards, ensure_ascii=False, indent=2, allow_nan=False)


def mechanism_prompt_view(cards, case_scores=None):
    """Include the latest supporting case and counterexample for each card."""
    view = []
    for card in cards:
        if case_scores is not None:
            similar = top_cases(card["evidence"], case_scores, lambda case: case["begin_time"][:10],
                                itemgetter("end_time", "begin_time"))
            if similar:
                view.append({**card, "evidence": similar})
                continue
        evidence = []
        for kind in ("support", "counterexample"):
            latest = max(
                (case for case in card["evidence"] if case["type"] == kind),
                key=itemgetter("end_time", "begin_time"),
                default=None,
            )
            if latest is not None:
                evidence.append(latest)
        view.append({**card, "evidence": evidence})
    return view


class ChatModel:
    def __init__(self, model, base_url):
        self.model = model
        self.base_url = base_url.rstrip("/")
        local = urlsplit(self.base_url).hostname in {"localhost", "127.0.0.1", "::1"}
        self.opener = build_opener(ProxyHandler({})) if local else build_opener()
        self.identity = {"provider": "chat", "model": model, "base_url": self.base_url}

    def complete(self, messages, archive_path=None):
        body = {"model": self.model, "temperature": 0, "messages": messages}
        headers = {"Content-Type": "application/json"}
        key = os.getenv("DREAMCAST_API_KEY")
        if key:
            headers["Authorization"] = "Bearer " + key
        request = Request(self.base_url + "/chat/completions", data=json.dumps(body).encode(), headers=headers)
        start = monotonic()
        with self.opener.open(request, timeout=180) as response:
            reply = json.load(response)
        choice = reply["choices"][0]
        content = choice["message"].get("content")
        record = {"id": reply.get("id"), "model": reply.get("model"),
                  "content": content, "finish_reason": choice.get("finish_reason"),
                  "usage": reply.get("usage"), "elapsed_seconds": monotonic() - start}
        try:
            message = content.strip() if isinstance(content, str) else ""
            if not (message.startswith("<answer>") and message.endswith("</answer>")):
                raise ValueError("模型回复应使用 <answer> 和 </answer> 包裹完整 JSON 对象")
            result = json.loads(message[len("<answer>"):-len("</answer>")])
            if not isinstance(result, dict):
                raise ValueError("模型应返回一个 JSON 对象")
            return result
        except ValueError as error:
            record["validation_error"] = str(error)
            raise
        finally:
            if archive_path is not None:
                archive_path.parent.mkdir(parents=True, exist_ok=True)
                with archive_path.open("x", encoding="utf-8") as stream:
                    json.dump(record, stream, ensure_ascii=False, indent=2)


class Client:
    def __init__(self, prompt_dir, model=None, base_url=None):
        schema_dir = Path(__file__).resolve().parents[1] / "schemas"
        self.prompts = {s: (Path(prompt_dir) / (s+".txt")).read_text() for s in STAGES}
        for marker, file, title in (
            ("{{state_field_definitions}}", "world_state.md", "状态快照字段定义"),
            ("{{mechanism_field_definitions}}", "world_mechanisms.md", "K2 机制卡字段定义"),
            ("{{hypothesis_field_definitions}}", "hypotheses.md", "未来假设字段定义"),
            ("{{experience_field_definitions}}", "experiences.md", "K3 想象与决策经验字段定义"),
        ):
            schema = (schema_dir / file).read_text()
            definitions = schema.split("## 字段定义\n", 1)[1].split("\n## ", 1)[0].strip()
            for stage, prompt in self.prompts.items():
                self.prompts[stage] = prompt.replace(marker, title + "\n" + definitions)
        self.response_dir = None
        self.mechanism_case_scores = None
        self.experience_case_scores = None
        self.chat = ChatModel(model, base_url) if model else None

    def call(self, stage, inputs):
        sections = []
        for key, value in inputs.items():
            if key == "表征规范":
                content = render_standards(value, include_calculation=(stage == STAGES[0]))
            elif isinstance(value, dict) and set(value) == {"rows","columns"}:
                columns, rows = value["columns"], value["rows"]
                if columns[0] == "time":
                    columns = ["step", *columns]
                    rows = ([step, *row] for step, row in enumerate(rows))
                lines = [" | ".join(columns)]
                lines.extend(" | ".join(map(str, row)) for row in rows)
                content = "\n".join(lines)
            else:
                if key in ("机制库", "对应机制"):
                    value = mechanism_prompt_view(value, self.mechanism_case_scores)
                content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
            sections.append(key + "\n" + content)
        messages = [{"role":"system","content":SYSTEM},
                    {"role":"user","content":"\n\n".join(sections) + "\n\n" + self.prompts[stage]}]
        if self.chat:
            archive_path = None
            if self.response_dir is not None:
                arm, directory = self.response_dir
                branch = inputs.get("本分支假设", {}).get("hypothesis_id", "")
                archive_path = directory / f"{arm}_{stage}_{branch}_{uuid4().hex}.json"
            result = self.chat.complete(messages, archive_path=archive_path)
        else:
            result = fixture(stage, inputs)
        return {"messages": messages, "result": result}


def fixture(stage, p):
    if stage == STAGES[0]:
        rows = p["历史观测"]["rows"]
        first, last = rows[-2:]
        direction = "上升" if last[1] > first[1] else "下降" if last[1] < first[1] else "持平"
        phenomenon = {"name": f"末段功率{direction}",
                      "description": f"{first[0]} 至 {last[0]}，相邻两次实发功率读数分别为 {first[1]} 和 {last[1]}。"}
        return {"current_world_state": {
                "observed_state": {"features":[phenomenon],
                                   "context_description":f"流程示例：{p['历史观测']['rows'][0][0]} 至 {p['预测原点']} 的情境已提供。"},
                "inferred_state":{"latent_states":[],"mechanism_effects":[]}},
                "mechanism_updates":[]}
    if stage == STAGES[1]:
        return {"hypotheses":[{"hypothesis_id": k,"context_assumption":"流程占位","mechanism_ids":[],
                "mechanism_assumption":"模拟假设","consequence":"示例轨迹接近昨日同期","confidence":0.5}
                for k in ("H1","H2")]}
    if stage == STAGES[2]:
        values = [row[1] for row in p["历史观测"]["rows"]]
        if p["本分支假设"]["hypothesis_id"] == "H2":
            values = [0.9*x for x in values]
        return {"simulation_process":"流程示例：沿用上一日曲线形状。",
                "predicted_values":[[step, value] for step, value in enumerate(values)]}
    if stage == STAGES[3]:
        return {"decision_reason":"固定选第一条以检查流程。","final_simulation_process":"沿用第一条分支。",
                "final_prediction":p["分支推演"][0]["predicted_values"]}
    return {"feedback_analysis":"模拟结算，仅测试输入和存储。","experience_updates":[
            {"experience_id":"E_001","action":"revise" if any(
                e["experience_id"] == "E_001" for e in p["已有经验索引"]) else "add","category": "simulation_decision","outcome_feedback":"已对齐真实功率。",
             "experience_summary":"示例记录，仅供流程测试。"}],"mechanism_updates":[]}
