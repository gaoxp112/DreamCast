# K3 想象与推演经验

## 字段定义

想象与推演经验是 Agent 对历史预测任务中的情境想象、机制假设和未来推演进行记录，并在真实结果出现后形成反馈与可复用经验的知识。经验由稳定条目和案例列表组成。v1.2 直接发布唯一分支的轨迹，没有自主决策阶段。

| 字段 | 是否需要模型输出 | 定义与填写要求 |
|---|---|---|
| action | 是 | 本次更新动作，取 add 或 revise。仅用于提交请求。 |
| experience_id | 是 | 经验条目的稳定标识，如 E_001。在本组内唯一，跨窗口修订时沿用。 |
| category | 是 | context_imagination 为情境想象经验；simulation_decision 沿用已有类别名称，在 v1.2 中仅表示单路推演经验。一条经验按要指导的环节归类，同一过程可以支撑多条经验。 |
| experience_summary | 是 | 模型填写的最新完整总结。写明哪些条件下可复用、应保留或调整什么判断。修订时综合已有认识与本次反馈。 |
| cases | 否（程序填写） | 程序维护的来源案例列表。一条经验可以来自多个窗口，一个窗口可被多条经验引用。 |
| cases[].window_id | 否（程序填写） | 程序填写。贡献本案例的窗口号。 |
| cases[].current_state | 否（程序填写） | 程序填写。指向该窗发布时的完整状态快照。 |
| cases[].process_record | 否（程序填写） | 程序填写。指向该窗冻结的预测文件；相关假设、推演轨迹和依据可在其中回查。 |
| outcome_feedback | 是 | 写在本次更新条目的顶层，程序存入 cases[].outcome_feedback。只写与本条经验有关的时段、分支、观测结果及判断局限。 |

反馈时先查已有经验索引。确有新的可复用认识，使用 action=add 和未使用的 experience_id。已有经验需要补充案例、缩小适用范围或纠正结论时，使用 action=revise、原 ID 和原类别。两种操作均提交 experience_id、category、该条经验的最新 experience_summary 及本窗的 outcome_feedback。旧案例由程序保留。重复情形没有新增价值时，experience_updates 填 []。同一批操作每个 ID 至多出现一次。action 只出现在更新请求中。

## 第一版的读写方式

写入通过结构化更新接口完成。模型在回复中提交 `mechanism_updates` 或 `experience_updates`，程序校验并执行新增、修订，或接受空更新。

读取由程序按阶段提供。提出假设和单路推演时，分别注入本组对应类别最近更新的经验，条数由配置决定。到期反馈时提供本组全部经验索引。每项只包含 `experience_id`、`category` 和最新的 `experience_summary`，开启案例检索时附上选中的历史案例。`cases` 保存逐窗依据，`process_record` 指向可供回放的冻结过程。

## 完整记录示例

下面是虚构反馈，一份经验在两个窗口得到完善。

```json
{
  "experience_id": "E_001",
  "category": "simulation_decision",
  "experience_summary": "白天高云增加时，结合同时段辐射与持续时长决定是否下调；若辐射只短时减弱，保留功率随后恢复的分支。",
  "cases": [
    {
      "window_id": "W01",
      "current_state": "A-W01",
      "process_record": "window_001/A_prediction.json",
      "outcome_feedback": "2024-09-09 12:00 至 13:00，高云增加但辐射仍强，最终选择的持续回落分支低估功率。"
    },
    {
      "window_id": "W04",
      "current_state": "A-W04",
      "process_record": "window_004/A_prediction.json",
      "outcome_feedback": "2024-09-12 12:00 至 13:00，辐射短时减弱后恢复，持续下调的分支未能反映实际回升。"
    }
  ]
}
```
