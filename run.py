# -*- coding: utf-8 -*-
"""EviTrust 证据一致性可信推理系统 —— 统一入口。

用法：
    python run.py            # 默认 http://127.0.0.1:8000
    python run.py 8080       # 指定端口
    python run.py --check    # 只做数据与引擎自检，不起服务
"""
from __future__ import annotations

import sys

from evitrust import server


def selfcheck():
    from evitrust import bench, knowledge, qa, search, vision
    print("[1/5] 知识库：%d 症状 / %d 病害 / %d 规则 / %d 边"
          % (len(knowledge.SYMPTOMS), len(knowledge.DISEASES), len(knowledge.RULES), len(knowledge.EDGES)))
    r = knowledge.infer(["water_soaked", "fast_spread", "white_growth", "humid"])
    print("      晚疫病示例 → %s（触发 %s，分 %d）"
          % (r["candidate"]["name"], ",".join(f["rule"] for f in r["rule"]["fired"]), r["candidate"]["score"]))
    print("[2/5] 图谱：%d 节点 / %d 边 / %d 来源；题库 %d 题"
          % (len(search.KG["nodes"]), len(search.KG["edges"]), len(search.KG["sources"]),
             len(search.build_questions())))
    print("[3/5] 视觉：%d 类 / %d 演示查询" % (len(vision.CLASSES), len(vision.FIX["queries"])))
    ev = qa.evaluate()
    print("[4/5] 问答：%d 题，作答正确 %d/%d，缺记录拒答 %d/%d"
          % (ev["n"], ev["answered_correct"], ev["n_answerable"],
             ev["refused_unanswerable"], ev["n_unanswerable"]))
    cov = bench.coverage_report()
    print("[5/5] 机制自检：规则覆盖率 %.2f%%，折扣/无折扣 D-S 覆盖率 %.2f%%/%.2f%%"
          % (cov["rule_coverage_pct"], cov["ds_discounted_coverage_pct"], cov["ds_undiscounted_coverage_pct"]))
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    if "--check" in args:
        raise SystemExit(selfcheck())
    port = 8000
    for a in args:
        if a.isdigit():
            port = int(a)
    server.serve(port=port)
