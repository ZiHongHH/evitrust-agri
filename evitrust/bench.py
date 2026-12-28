# -*- coding: utf-8 -*-
"""机制自检：用合成病例核对框架中的“机制方向”，不用于宣称诊断准确率。

本脚本只报告对参数细节不敏感的量：
  · 规则层的预测覆盖率（拒识比例）
  · 无折扣 D-S 与折扣 D-S 的覆盖率差异（折扣用于减少完全冲突导致的拒识）
  · 规则等价扩容时扫描式与议程式的规则检查次数（含减少比例）
论文表 4—表 9 的准确率、F1、延迟等数值来自原始实验运行的结果快照（results/exp_*.json），
本脚本不复算这些数值，也不与其比较。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from . import knowledge as K

RESULTS = Path(__file__).resolve().parent.parent / "results"


def gen_cases(n=800, seed=20261027, missing=0.0, flip=0.0):
    rnd = random.Random(seed)
    cases = []
    for _ in range(n):
        y = rnd.randrange(len(K.DISEASES))
        d = K.DISEASES[y]
        st = []
        for s in K.SYMPTOMS:
            v = 1 if rnd.random() < K.NB_P[s][d] else 0
            if rnd.random() < missing:
                v = None
            elif v is not None and rnd.random() < flip:
                v = 1 - v
            st.append(v)
        cases.append((st, d))
    return cases


def coverage_report(cases=None, rules=None):
    cases = cases or gen_cases()
    rules = rules or K.RULES
    n = len(cases)
    rule_cand = 0
    ds_disc = 0
    ds_raw = 0
    checks_scan = checks_agenda = 0
    rounds = 0
    for st, _ in cases:
        rs = K.forward_chain(st, "scan", rules)
        checks_scan += rs["checks"]
        rounds += rs["rounds"]
        if rs["ranking"]:
            rule_cand += 1
        pos = K.positives(st)
        idx = {}
        for r in rules:
            for p in r["all"] + r["any"]:
                idx.setdefault(p, []).append(r["id"])
        related = set()
        for p in pos:
            related.update(idx.get(p, ()))
        checks_agenda += len(related)
        if not K.ds_combine(st, discount=True)["refused"]:
            ds_disc += 1
        if not K.ds_combine(st, discount=False)["refused"]:
            ds_raw += 1
    return {
        "n": n,
        "rule_coverage_pct": round(rule_cand / n * 100, 2),
        "ds_discounted_coverage_pct": round(ds_disc / n * 100, 2),
        "ds_undiscounted_coverage_pct": round(ds_raw / n * 100, 2),
        "mean_rule_rounds": round(rounds / n, 2),
        "mean_checks_scan": round(checks_scan / n, 2),
        "mean_checks_agenda": round(checks_agenda / n, 2),
    }


def rule_scaling(factors=(1, 40)):
    """规则等价复制：只模拟冗余匹配压力，不代表知识语义增长。"""
    base = K.RULES
    rows = []
    for f in factors:
        rules = [dict(r, id=f"{r['id']}#{i}") for i in range(f) for r in base]
        rep = coverage_report(gen_cases(), rules)
        rows.append({
            "rules": len(rules),
            "scan_checks": rep["mean_checks_scan"],
            "agenda_checks": rep["mean_checks_agenda"],
        })
    a, b = rows[0], rows[-1]
    red = (b["scan_checks"] - b["agenda_checks"]) / b["scan_checks"] * 100
    red7 = (a["scan_checks"] - a["agenda_checks"]) / a["scan_checks"] * 100
    return {"rows": rows, "reduction_pct_small": round(red7, 2), "reduction_pct_large": round(red, 2),
            "note": "检查次数口径：扫描式=规则数×轮数；议程式=进入议程的规则数（每例计一次）"}


def main():
    RESULTS.mkdir(exist_ok=True)
    base = coverage_report()
    print("机制自检（800 例合成病例，种子 20261027）")
    print("  规则层预测覆盖率: %.2f%%   平均轮数: %.2f   扫描检查: %.2f   议程检查: %.2f"
          % (base["rule_coverage_pct"], base["mean_rule_rounds"],
             base["mean_checks_scan"], base["mean_checks_agenda"]))
    print("  折扣 D-S 覆盖率: %.2f%%   无折扣 D-S 覆盖率: %.2f%%（差异来自完全冲突拒识）"
          % (base["ds_discounted_coverage_pct"], base["ds_undiscounted_coverage_pct"]))
    sc = rule_scaling()
    print("  规则扩容:", sc["rows"])
    print("  检查次数减少: 7 条时 %.2f%%，280 条时 %.2f%%" % (sc["reduction_pct_small"], sc["reduction_pct_large"]))
    out = {"coverage": base, "scaling": sc}
    (RESULTS / "live_mechanism_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("  -> results/live_mechanism_check.json")


if __name__ == "__main__":
    main()
