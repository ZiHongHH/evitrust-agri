# -*- coding: utf-8 -*-
"""小样本视觉校准：原型、有效样本数收缩（分布校准简式）与清晰度加权。

只用标准库；特征为 data/vision.json 中可复现的合成 32 维单位向量，用于演示机制：
  · 类原型 = 支持集加权均值；
  · 有效样本数 n_eff = (Σw)² / Σw²（Kish），等权 5-shot 时为 5，加权后下降；
  · 校准 = 原型按 n_eff/(n_eff+1) 向全局均值收缩，即先验占比 1/(n_eff+1)
    （1-shot 为 1/2，5-shot 为 1/6，与论文 4.4 节的解释一致）。

说明：本模块只做机制检视，不报告准确率。论文表 7 的 A/B/C 准确率来自 ResNet12 特征
上的原始实验，记录在 results/exp_vision.json。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
FIX = json.loads((DATA / "vision.json").read_text(encoding="utf-8"))
CLASSES = FIX["classes"]
TEMP = 0.10


def _mean(vecs, weights=None):
    dim = len(vecs[0])
    weights = weights or [1.0] * len(vecs)
    s = sum(weights) or 1.0
    return [sum(w * v[i] for v, w in zip(vecs, weights)) / s for i in range(dim)]


def _l2(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def _softmax(scores):
    m = max(scores)
    ex = [math.exp((s - m) / TEMP) for s in scores]
    z = sum(ex)
    return [e / z for e in ex]


def support_set(condition="A"):
    """A 四张清晰图；B 再加第五张清晰原图；C 第五张换成同一张图的失焦版本。"""
    out = {}
    for c in CLASSES:
        s = FIX["support"][c]
        items = [{"vec": x["vec"], "clarity": x["clarity"]} for x in s["clean"][:4]]
        if condition == "B":
            items.append({"vec": s["clean"][4]["vec"], "clarity": s["clean"][4]["clarity"]})
        elif condition == "C":
            items.append({"vec": s["blur"]["vec"], "clarity": s["blur"]["clarity"]})
        out[c] = items
    return out


def prototypes(condition="A", clarity_weight=False, calibrate=False):
    sup = support_set(condition)
    protos, neffs, shares = {}, {}, {}
    for c in CLASSES:
        vecs = [x["vec"] for x in sup[c]]
        w = [x["clarity"] for x in sup[c]] if clarity_weight else [1.0] * len(vecs)
        p = _l2(_mean(vecs, w))
        sw = sum(w)
        neff = (sw * sw) / sum(v * v for v in w) if sw else 1.0
        protos[c] = p
        neffs[c] = neff
        shares[c] = 1.0 / (neff + 1.0)
    g = _l2(_mean([protos[c] for c in CLASSES]))
    before = dict(protos)
    if calibrate:
        protos = {c: _l2([(neffs[c] * protos[c][i] + g[i]) / (neffs[c] + 1)
                          for i in range(len(g))]) for c in CLASSES}
    return {"protos": protos, "raw": before, "neff": neffs, "prior_share": shares,
            "global_mean": g, "calibrated": calibrate, "condition": condition,
            "clarity_weight": clarity_weight}


def classify(vec, condition="A", clarity_weight=False, calibrate=False):
    info = prototypes(condition, clarity_weight, calibrate)
    sims = {c: _cos(vec, info["protos"][c]) for c in CLASSES}
    ps = _softmax([sims[c] for c in CLASSES])
    order = sorted(CLASSES, key=lambda c: -sims[c])
    return {
        "top1": order[0],
        "ranking": [{"label": c, "sim": round(sims[c], 4), "p": round(ps[CLASSES.index(c)], 4)} for c in order],
        "neff": {c: round(info["neff"][c], 3) for c in CLASSES},
        "prior_share": {c: round(info["prior_share"][c], 4) for c in CLASSES},
        "prototypes": info,
    }


def inspect(query_id=None):
    if query_id:
        q = next((x for x in FIX["queries"] if x["id"] == query_id), FIX["queries"][0])
    else:
        # 默认展示一张在常规设置下能被正确判定的查询，便于观察机制差异
        q = next((x for x in FIX["queries"]
                  if classify(x["vec"], "B")["top1"] == x["y"]), FIX["queries"][0])
    out = {"query": {"id": q["id"], "label": q["y"]}, "variants": []}
    for cond in ("A", "B", "C"):
        for name, cw, cal in [("普通原型", False, False), ("仅清晰度加权", True, False),
                              ("仅分布校准", False, True), ("校准＋加权", True, True)]:
            r = classify(q["vec"], cond, cw, cal)
            out["variants"].append({
                "condition": cond, "method": name, "top1": r["top1"],
                "correct": r["top1"] == q["y"],
                "top3": r["ranking"][:3],
                "neff": r["neff"][CLASSES[0]], "prior_share": r["prior_share"][CLASSES[0]],
            })
    return out


def support_table(condition="C"):
    """返回某条件下的支持集概览（供前端展示清晰度与权重）。"""
    sup = support_set(condition)
    rows = []
    for c in CLASSES:
        cl = [round(x["clarity"], 3) for x in sup[c]]
        wsum = sum(cl)
        rows.append({"cls": c, "clarity": cl,
                     "weight_share": [round(x / wsum, 3) for x in cl]})
    return {"condition": condition, "rows": rows}


if __name__ == "__main__":
    r = inspect()
    print("查询:", r["query"])
    for v in r["variants"]:
        print("  %s %-12s top1=%-8s 正确=%-5s n_eff=%.2f 先验占比=%.3f"
              % (v["condition"], v["method"], v["top1"], v["correct"], v["neff"], v["prior_share"]))
    print(support_table("C"))
