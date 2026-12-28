# -*- coding: utf-8 -*-
"""证据表示层与推理层：语义网络、产生式规则、朴素贝叶斯、D-S 证据组合与线性融合。

三种推理共用一个三态观察向量 x ∈ {1, 0, None}^12：
  1 = 明确观察到阳性，0 = 明确观察到阴性（未出现），None = 未知（未询问/未记录）。
规则与 D-S 只使用阳性；朴素贝叶斯同时使用阳性与显式阴性，并跳过未知维度。
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
KB = json.loads((DATA / "kb.json").read_text(encoding="utf-8"))

SYMPTOMS = [s["id"] for s in KB["symptoms"]]
SYM_NAME = {s["id"]: s["name"] for s in KB["symptoms"]}
DISEASES = [d["id"] for d in KB["diseases"]]
DIS_NAME = {d["id"]: d["name"] for d in KB["diseases"]}
ADVICE = {d["id"]: d["advice"] for d in KB["diseases"]}
RULES = KB["rules"]
PRIOR = KB["prior"]
NB_P = KB["nb_p"]
DS_Q = KB["ds_q"]
FUSION = KB["fusion"]
EDGES = KB["edges"]

ADVICE_NODES = {d + "_advice" for d in DISEASES}


# --------------------------------------------------------------------------
# 输入规范化
# --------------------------------------------------------------------------
def to_state(observations=None, state=None):
    """接受症状 id 列表，或长度 12 的三态向量；返回长度 12 的 1/0/None 列表。"""
    if state is not None:
        if len(state) != len(SYMPTOMS):
            raise ValueError("state 长度必须为 %d" % len(SYMPTOMS))
        out = []
        for v in state:
            if v is None:
                out.append(None)
            elif v in (0, 1) and not isinstance(v, bool):
                out.append(int(v))
            else:
                raise ValueError("state 取值只能是 1、0 或 None")
        return out
    obs = list(observations or [])
    unknown = [s for s in obs if s not in SYM_NAME]
    if unknown:
        raise ValueError("未知症状：%s" % ", ".join(sorted(set(unknown))))
    st = [None] * len(SYMPTOMS)
    for s in set(obs):
        st[SYMPTOMS.index(s)] = 1
    return st


def positives(state):
    return {SYMPTOMS[i] for i, v in enumerate(state) if v == 1}


# --------------------------------------------------------------------------
# 前向链：扫描式与议程式
# --------------------------------------------------------------------------
def forward_chain(state, method="agenda", rules=None):
    """正 Horn 前向链。返回触发规则、候选、检查次数与推理轮次。

    检查次数口径（与第二次课堂报告一致）：
      扫描式 = 每轮遍历全部规则，故 = 规则数 × 轮数；
      议程式 = 仅对“至少一个前件出现在观察中”的规则建议程，故 = 进入议程的规则数。
    """
    rules = rules or RULES
    facts = set(positives(state))
    fired = set()
    fired_info = []
    rounds = 0
    checks = 0
    seen = set()
    while True:
        rounds += 1
        new_facts = set()
        if method == "scan":
            checks += len(rules)
            queue = rules
        else:
            # 倒排索引：症状 -> 可能相关的规则
            index = {}
            for r in rules:
                for p in r["all"] + r["any"]:
                    index.setdefault(p, []).append(r["id"])
            related = set()
            for p in facts:
                related.update(index.get(p, ()))
            agenda = [r for r in rules if r["id"] in related and r["id"] not in fired and r["id"] not in seen]
            for r in agenda:
                seen.add(r["id"])
            checks += len(agenda)
            queue = agenda
        for r in queue:
            if r["id"] in fired:
                continue
            ok_all = set(r["all"]) <= facts
            ok_any = (not r["any"]) or bool(set(r["any"]) & facts)
            if ok_all and ok_any:
                fired.add(r["id"])
                fired_info.append({
                    "rule": r["id"], "text": r["text"], "conclusion": r["conclusion"],
                    "weight": r["weight"], "premises": list(r["all"]) + list(r["any"]),
                })
                if r["conclusion"] not in facts:
                    new_facts.add(r["conclusion"])
        facts |= new_facts
        if not new_facts:
            break
        if rounds > 32:            # 防御：知识库无环，正常不会触发
            break
    scores = {}
    for it in fired_info:
        scores[it["conclusion"]] = scores.get(it["conclusion"], 0) + it["weight"]
    for d in scores:
        scores[d] += 3 * sum(1 for it in fired_info if it["conclusion"] == d)
    ranking = sorted(scores.items(), key=lambda kv: (-kv[1], DISEASES.index(kv[0])))
    return {
        "method": method,
        "rounds": rounds,
        "checks": checks,
        "facts": sorted(facts & set(DISEASES)),
        "fired": fired_info,
        "scores": {d: s for d, s in ranking},
        "ranking": [{"disease": d, "name": DIS_NAME[d], "score": s} for d, s in ranking],
    }


# --------------------------------------------------------------------------
# 朴素贝叶斯
# --------------------------------------------------------------------------
def nb_posterior(state):
    logs = []
    for di, d in enumerate(DISEASES):
        lp = math.log(PRIOR[di])
        for si, s in enumerate(SYMPTOMS):
            v = state[si]
            if v is None:
                continue                      # 缺失维度不进入乘积（相当于边缘化）
            p = NB_P[s][d]
            p = min(max(p, 1e-6), 1 - 1e-6)
            lp += math.log(p) if v == 1 else math.log(1 - p)
        logs.append(lp)
    m = max(logs)
    exps = [math.exp(l - m) for l in logs]
    z = sum(exps) or 1.0
    probs = [e / z for e in exps]
    order = sorted(range(len(DISEASES)), key=lambda i: (-probs[i], DISEASES.index(DISEASES[i])))
    return {
        "log_scores": {DISEASES[i]: round(logs[i], 6) for i in range(len(DISEASES))},
        "probs": {DISEASES[i]: probs[i] for i in range(len(DISEASES))},
        "ranking": [{"disease": DISEASES[i], "name": DIS_NAME[DISEASES[i]], "p": probs[i]} for i in order],
    }


# --------------------------------------------------------------------------
# D-S 证据理论
# --------------------------------------------------------------------------
THETA = "Θ"


def _bpa(symptom, discount=True):
    q = DS_Q[symptom] if discount else 1.0
    targets = [d for d in DISEASES if NB_P[symptom][d] >= 0.45]
    if not targets or q <= 0:
        return {THETA: 1.0}
    m = {d: q / len(targets) for d in targets}
    rest = 1.0 - q
    if rest > 0:
        m[THETA] = rest
    return m


def ds_combine(state, discount=True):
    """只允许单病害与全集焦元；累计空集质量保留，末端按幸存质量归一化。"""
    mass = {THETA: 1.0}
    support = [SYMPTOMS[i] for i, v in enumerate(state) if v == 1]
    conflict_total = 0.0
    for s in support:
        e = _bpa(s, discount)
        new = {}
        added_conflict = 0.0
        for a, ma in mass.items():
            for b, mb in e.items():
                if a == THETA:
                    inter = b
                elif b == THETA:
                    inter = a
                elif a == b:
                    inter = a
                else:
                    inter = None
                if inter is None:
                    added_conflict += ma * mb
                else:
                    new[inter] = new.get(inter, 0.0) + ma * mb
        conflict_total += added_conflict
        mass = new
    surviving = sum(mass.values())
    if surviving <= 1e-12:
        return {
            "discount": discount, "refused": True, "reason": "完全冲突", "conflict": 1.0,
            "mass": {THETA: 1.0}, "belief": {d: 0.0 for d in DISEASES},
            "plausibility": {d: 0.0 for d in DISEASES},
            "ranking": [], "support": support,
        }
    norm = {k: v / surviving for k, v in mass.items()}
    belief = {d: norm.get(d, 0.0) for d in DISEASES}
    plaus = {d: norm.get(d, 0.0) + norm.get(THETA, 0.0) for d in DISEASES}
    order = sorted(DISEASES, key=lambda d: (-belief[d], DISEASES.index(d)))
    return {
        "discount": discount,
        "refused": False,
        "conflict": conflict_total,
        "mass": {k: norm[k] for k in norm},
        "belief": belief,
        "plausibility": plaus,
        "ranking": [{"disease": d, "name": DIS_NAME[d], "bel": belief[d], "pl": plaus[d]} for d in order],
        "support": support,
    }


# --------------------------------------------------------------------------
# 线性融合
# --------------------------------------------------------------------------
def hybrid(state):
    rule = forward_chain(state, "agenda")
    nb = nb_posterior(state)
    ds = ds_combine(state, discount=True)
    cand = rule["scores"]
    H = {}
    for d in DISEASES:
        ind = 1.0 if d in cand else 0.0
        H[d] = FUSION["rule"] * ind + FUSION["nb"] * nb["probs"][d] + FUSION["ds"] * ds["belief"][d]
    order = sorted(DISEASES, key=lambda d: (-H[d], DISEASES.index(d)))
    return {
        "weights": FUSION,
        "scores": H,
        "ranking": [{"disease": d, "name": DIS_NAME[d], "h": H[d]} for d in order],
        "components": {"rule_indicator": cand, "nb": nb["probs"], "ds_belief": ds["belief"]},
    }


# --------------------------------------------------------------------------
# 语义网络路径
# --------------------------------------------------------------------------
def build_adjacency(edges=None):
    adj = {}
    for e in edges or EDGES:
        adj.setdefault(e["from"], []).append(e)
    return adj


def bfs_path(start, goal, edges=None, max_depth=6):
    """广度优先：返回最少跳数路径及其边（含来源编号）。"""
    adj = build_adjacency(edges)
    if start == goal:
        return {"path": [start], "edges": [], "found": True, "expanded": 0}
    q = deque([[start]])
    seen = {start}
    expanded = 0
    while q:
        path = q.popleft()
        expanded += 1
        if len(path) > max_depth:
            continue
        for e in adj.get(path[-1], []):
            nxt = e["to"]
            if nxt in seen:
                continue
            new_path = path + [nxt]
            if nxt == goal:
                chain = _edge_chain(new_path, adj)
                return {"path": new_path, "edges": chain, "found": True, "expanded": expanded}
            seen.add(nxt)
            q.append(new_path)
    return {"path": [], "edges": [], "found": False, "expanded": expanded}


def _edge_chain(path, adj):
    chain = []
    for a, b in zip(path, path[1:]):
        for e in adj.get(a, []):
            if e["to"] == b:
                chain.append({"from": a, "to": b, "rel": e["rel"], "src": e["src"]})
                break
    return chain


def label(node_id):
    if node_id in SYM_NAME:
        return SYM_NAME[node_id]
    if node_id in DIS_NAME:
        return DIS_NAME[node_id]
    if node_id.endswith("_advice"):
        return DIS_NAME[node_id[: -len("_advice")]] + "·建议"
    return node_id


# --------------------------------------------------------------------------
# 对外统一入口
# --------------------------------------------------------------------------
def graph_support(state):
    """列出阳性观察在语义网络中的关联边，即使不构成候选（可解释性要求）。"""
    pos = positives(state)
    out = []
    for e in EDGES:
        if e["from"] in pos and e["rel"] == "提示":
            out.append({"symptom": e["from"], "symptom_name": SYM_NAME[e["from"]],
                        "disease": e["to"], "disease_name": DIS_NAME[e["to"]], "src": e["src"]})
    return out


def infer(observations=None, state=None):
    st = to_state(observations, state)
    rule = forward_chain(st, "agenda")
    rule_scan = forward_chain(st, "scan")
    nb = nb_posterior(st)
    ds = ds_combine(st, discount=True)
    ds_raw = ds_combine(st, discount=False)
    hy = hybrid(st)
    top = rule["ranking"][0] if rule["ranking"] else None
    paths = []
    if top:
        for e in EDGES:
            if e["from"] == top["disease"] and e["rel"] == "建议":
                p = bfs_path(top["disease"], e["to"])
                paths.append({
                    "disease": top["disease"], "disease_name": top["name"],
                    "advice": ADVICE[top["disease"]],
                    "nodes": [label(n) for n in p["path"]],
                    "edges": p["edges"],
                })
    return {
        "state": st,
        "positives": [{"id": s, "name": SYM_NAME[s]} for s in SYMPTOMS if st[SYMPTOMS.index(s)] == 1],
        "rule": {k: v for k, v in rule.items() if k not in ("scores",)},
        "rule_scan_checks": rule_scan["checks"],
        "nb": nb,
        "ds": ds,
        "ds_nodiscount": {"refused": ds_raw["refused"], "conflict": ds_raw["conflict"],
                          "belief": ds_raw["belief"], "ranking": ds_raw["ranking"]},
        "hybrid": hy,
        "graph_support": graph_support(st),
        "advice_paths": paths,
        "candidate": top,
        "verdict": _verdict(top, st),
    }


def _verdict(top, state):
    pos = positives(state)
    if not pos:
        return {"level": "refuse", "text": "未输入任何阳性观察，系统不给候选。"}
    if not top:
        rel = graph_support(state)
        if rel:
            names = sorted({r["disease_name"] for r in rel})
            return {"level": "insufficient",
                    "text": "证据不足：现有观察只与 %s 有单条关联，尚无规则的全部前件成立，系统不给候选；"
                            "请补充观察或转农技人员复核。" % "、".join(names)}
        return {"level": "insufficient", "text": "证据不足：现有观察未触发任何规则，系统不给候选。"}
    return {"level": "candidate",
            "text": "候选：%s（教学排序分 %d，非概率、非置信度）。仍需农技人员复核。" % (top["name"], top["score"])}
