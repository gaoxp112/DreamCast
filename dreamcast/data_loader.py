"""Read paired PV replay windows. Future target values are exposed through reveal()."""
import csv
import hashlib
from datetime import datetime, timedelta, timezone
from math import isfinite


TIME_FORMAT = "%Y-%m-%d %H:%M"


def pv_time(value):
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is not None:
        moment = moment.astimezone(timezone.utc)
    return moment.strftime(TIME_FORMAT)


class PVData:
    def __init__(self, spec, root):
        self.spec = spec
        source = root / spec["data_csv"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != self.spec["csv_sha256"]:
            raise ValueError("光伏数据版本与实验配置不一致")
        with (root / self.spec["window_manifest"]).open() as stream:
            self.windows = list(csv.DictReader(stream))
            for window in self.windows:
                for key in ("history_start", "forecast_origin", "target_start", "target_end"):
                    window[key] = pv_time(window[key])
        self.columns = [self.spec["target"], *self.spec["history_weather_fields"]]
        self.rows = {}
        with source.open(encoding="utf-8-sig", newline="") as stream:
            for record in csv.DictReader(stream):
                time = datetime.strptime(record[self.spec["time_field"]], "%Y/%m/%d %H:%M")
                stamp = time.strftime(TIME_FORMAT)
                self.rows[stamp] = {col: float(record[col]) for col in self.columns}

    def table(self, start, count, fields):
        start = datetime.fromisoformat(pv_time(start))
        delta = timedelta(minutes=self.spec["frequency_minutes"])
        rows = []
        for i in range(count):
            stamp = (start + i * delta).strftime(TIME_FORMAT)
            values = [self.rows[stamp][field] for field in fields]
            if not all(map(isfinite, values)):
                raise ValueError(f"{stamp} 数据缺失")
            rows.append([stamp, *values])
        return {"columns": ["time", *fields], "rows": rows}

    def inputs(self, window, arm):
        hist = self.table(window["history_start"], self.spec["history_steps"], self.columns)
        fields = self.spec["arms"][arm]["future_weather_fields"]
        if not set(fields) <= set(self.spec["history_weather_fields"]):
            raise ValueError("未来情境字段不在白名单内")
        future = self.table(window["target_start"], self.spec["horizon_steps"], fields)
        if hist["rows"][-1][0] != window["forecast_origin"] or future["rows"][-1][0] != window["target_end"]:
            raise ValueError("窗口时间范围有误")
        return hist, future

    def reveal(self, window, arm=None):
        visible = self.spec["arms"][arm]["future_weather_fields"] if arm is not None else ()
        fields = [col for col in self.columns if col not in visible]
        return self.table(window["target_start"], self.spec["horizon_steps"], fields)
