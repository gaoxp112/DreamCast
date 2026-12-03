"""Run the photovoltaic world-model prototype."""
import argparse
import hashlib
import os
from pathlib import Path
import re

import yaml

from . import __version__
from .data_loader import PVData
from .llm_client import Client, SYSTEM
from .workflow import run_arm
from .worldbook import initial_book


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", action="version", version=f"DreamCast v{__version__}")
    parser.add_argument("--config",type=Path,default=Path(__file__).resolve().parents[1] / "config.yaml")
    parser.add_argument("--provider",choices=["mock","chat"],default="mock")
    parser.add_argument("--arm",choices=["A","B","both"],default="both")
    parser.add_argument("--windows",type=int,default=1)
    parser.add_argument("--run-id",help="可选，另存为独立运行")
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--case-retrieval", action=argparse.BooleanOptionalAction, default=None,
                        help="开启或关闭基于历史目标序列的 Pearson 案例检索")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    use_retrieval = config.get("case_retrieval", False) if args.case_retrieval is None else args.case_retrieval
    if type(use_retrieval) is not bool:
        parser.error("case_retrieval 应为布尔值")
    root = args.config.resolve().parent
    if args.run_id is not None and not re.fullmatch(r"[A-Za-z0-9_-]+",args.run_id):
        parser.error("run-id 只能包含字母、数字、下划线、连字符")
    data = PVData(config["experiment"], root)
    model,url = None,None
    if args.provider == "chat":
        model,url = os.getenv("DREAMCAST_MODEL"),os.getenv("DREAMCAST_BASE_URL")
        if not model or not url:
            parser.error("chat 需要 DREAMCAST_MODEL 与 DREAMCAST_BASE_URL")
    client = Client(root / config["prompts"],model,url)
    seeds = initial_book(root / config["worldbook"])
    size = config["recent_experiences"]
    if type(size) != int or size < 0:
        parser.error("recent_experiences 应为非负整数")
    out = args.output_dir or root / config["outputs"]
    if args.run_id:
        out = out / args.run_id
    for arm in ["A","B"] if args.arm=="both" else [args.arm]:
        manifest = {"version":__version__,"hypothesis_count":1,"decision_stage":False,
                    "arm":arm,"provider":args.provider,"model":model,"base_url":url,"seeds":seeds,
                    "experiment":data.spec,"windows":data.windows,"recent_experiences":size,
                    "prompts_sha256":hashlib.sha256((SYSTEM+"\n"+"\n".join(client.prompts.values())).encode()).hexdigest()}
        if use_retrieval:
            manifest["case_retrieval"] = "pearson_history_v1"
        run_arm(data,client,out,arm,args.windows,seeds,size,manifest)
        print(f"{arm} 组 {args.windows} 个窗口已结算，{out}")


if __name__ == "__main__":
    main()
