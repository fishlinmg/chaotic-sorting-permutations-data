"""跑批公用部分：记录头、代码指纹、断点续跑（预登记_WP5.md §7）。"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def prereg_sha() -> str:
    return sha256_file(os.path.join(HERE, "预登记_WP5.md"))


def locate(*rel: str) -> str:
    """先找 ThinkPad 布局（同目录下的子目录），再找 VPS 布局（上一级）。"""
    for base in (HERE, os.path.join(HERE, "..")):
        p = os.path.join(base, *rel)
        if os.path.exists(p):
            return os.path.normpath(p)
    raise FileNotFoundError(os.path.join(*rel))


def fingerprint(paths: list[str]) -> dict:
    return {os.path.basename(p): sha256_file(p) for p in paths}


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def env() -> dict:
    import cryptography
    return {"host": platform.node(), "cpu": cpu_model(), "python": sys.version.split()[0],
            "numpy": np.__version__, "cryptography": cryptography.__version__,
            "loadavg": os.getloadavg()}


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def header(experiment: str, cfg: dict, code: dict) -> dict:
    return {"kind": "header", "experiment": experiment, "config": cfg,
            "config_hash": config_hash({"cfg": cfg, "code": code}),
            "prereg_sha256": prereg_sha(), "code": code, "env": env(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}


def load_jsonl(path: str) -> tuple[dict | None, list[dict]]:
    """读出记录头与完整的样本行；末尾半行忽略。"""
    if not os.path.exists(path):
        return None, []
    head, rows = None, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                break
            if rec.get("kind") == "header":
                head = rec
            else:
                rows.append(rec)
    return head, rows


def maxrss_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
