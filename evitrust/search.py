# -*- coding: utf-8 -*-
"""证据获取层：可追溯知识图谱上的多跳检索（BFS / A* / 学习评分 / 遗传调参 / MCTS / 剪枝）。

搜索状态为 (当前节点, 路径, 已访问集合)，转移受专家约束限制：
  · 只能沿 作物 -(易感)-> 病害、病害 -(建议)-> 建议 两类边展开；
  · 进入病害节点前必须通过“必要观察未支持”检查——若某条已观察症状没有指向该病害的 提示 边，
    该分支被剪掉并记录原因（这与论文表 6 的失效原因分类一致）。
目标状态：某个与全部已观察症状一致的病害的 建议 节点。
预算耗尽而队列未空时返回 unknown（不能据此断言知识库无支持）；队列空而未见目标才是 unsupported。
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
KG = json.loads((DATA / "kg.json").read_text(encoding="utf-8"))

NODES = {n["id"]: n for n in KG["nodes"]}
OUT = {}
IN = {}
for e in KG["edges"]:
    OUT.setdefault(e["from"], []).append(e)
    IN.setdefault(e["to"], []).append(e)
for k in OUT:
    OUT[k].sort(key=lambda e: e["to"])
NODE_INDEX = {n["id"]: i for i, n in enumerate(KG["nodes"])}


def node_label(nid):
    n = NODES.get(nid)
    return n["label"] if n else nid


def advices_of(disease_id):
    return [e["to"] for e in OUT.get(disease_id, []) if e["rel"] == "建议"]


def symptom_support(disease_id):
    return {e["from"] for e in IN.get(disease_id, []) if e["rel"] == "提示"}


def consistency(disease_id, observed_symptoms):
    """返回 (是否一致, 未支持的症状列表)。"""
    sup = symptom_support(disease_id)
    missing = [s for s in observed_symptoms if s not in sup]
    return (not missing), missing


# --------------------------------------------------------------------------
# 题库：从图谱自动生成“可答 / 不支持”两类检索题（半合成）
# --------------------------------------------------------------------------
def build_questions():
    qs = []
    crops = [n for n in KG["nodes"] if n["type"] == "作物"]
    for c in crops:
        dis = [e["to"] for e in OUT[c["id"]] if e["rel"] == "易感"]
        for d in dis:
            syms = sorted(symptom_support(d))
            qs.append({"id": f"Q-{d}", "crop": c["id"], "crop_name": c["label"],
                       "symptoms": syms, "target": advices_of(d)[0], "answerable": True})
        # 不支持题：把 A 作物的一个病害症状安到 B 作物上（跨作物不连通）
        other = [x for x in crops if x["id"] != c["id"]]
        if other:
            d_other = [e["to"] for e in OUT[other[0]["id"]] if e["rel"] == "易感"][0]
            syms = sorted(symptom_support(d_other))
            qs.append({"id": f"Q-{c['id']}-x", "crop": c["id"], "crop_name": c["label"],
                       "symptoms": syms, "target": None, "answerable": False})
    return qs


# --------------------------------------------------------------------------
# 搜索
# --------------------------------------------------------------------------
class Counters:
    def __init__(self):
        self.expanded = 0
        self.edge_checks = 0
        self.score_calls = 0
        self.pruned = 0
        self.recovered = 0

    def as_dict(self):
        return {"expanded": self.expanded, "edge_checks": self.edge_checks,
                "score_calls": self.score_calls, "pruned": self.pruned, "recovered": self.recovered}


def _consistent_disease(node_id, symptoms):
    return NODES[node_id]["type"] == "病害" and consistency(node_id, symptoms)[0]


def _h(node_id, symptoms):
    """固定长度启发：一致性只决定 0/1，不区分距离（论文 4.3 所述“固定长度 h 退化”）。"""
    n = NODES[node_id]
    if n["type"] == "建议":
        # 找到其父病害
        parents = [e["from"] for e in IN.get(node_id, []) if e["rel"] == "建议"]
        if parents and consistency(parents[0], symptoms)[0]:
            return 0
        return 3
    if n["type"] == "病害":
        return 0 if consistency(node_id, symptoms)[0] else 3
    return 2


def _goal(node_id, symptoms):
    n = NODES[node_id]
    if n["type"] != "建议":
        return False
    parents = [e["from"] for e in IN.get(node_id, []) if e["rel"] == "建议"]
    return bool(parents) and consistency(parents[0], symptoms)[0]


def _features(edge, node_id, symptoms, counters):
    """学习评分的 3 项特征：边类型先验、一致性收益、来源权威（演示用固定表）。"""
    nxt = edge["to"]
    ntype = NODES[nxt]["type"]
    prior = {"病害": 1.0, "建议": 0.6}.get(ntype, 0.2)
    # 计算一致性收益需要查看该病害的症状支持边 —— 会计入边检查
    _, missing = consistency(nxt, symptoms) if ntype == "病害" else (True, [])
    counters.edge_checks += len(IN.get(nxt, [])) if ntype == "病害" else 0
    counters.score_calls += 1
    cons = 1.0 if ntype == "病害" and not missing else 0.0
    auth = 1.0 if edge["src"] in ("S01", "S02", "S03", "S04") else 0.5
    return [prior, cons, auth]


def search(crop_id, symptoms, method="astar_manual", budget=8, weights=(1.0, 1.0, 0.0),
           prune="none", seed=20261226):
    """返回一次检索的完整轨迹。"""
    rnd = random.Random(seed)
    c = Counters()
    trace = []
    symptoms = list(symptoms)
    start = crop_id

    seq = [0]

    # 候选列表：每项 (priority, seq, node, path)
    def push(frontier, node, path, g):
        if method in ("learned", "ga"):
            edge = None
            parents = [e for e in OUT.get(path[-2], []) if e["to"] == node] if len(path) >= 2 else []
            if parents:
                edge = parents[0]
            if edge is not None:
                f = _features(edge, path[-2], symptoms, c)
                bonus = sum(w * x for w, x in zip(weights, f))
            else:
                bonus = 0.0
            h = _h(node, symptoms)
            prio = g + h - 0.05 * bonus
        elif method == "mcts":
            prio = rnd.random()
        elif method == "bfs":
            prio = 0                      # 纯先进先出：不使用任何启发式
        else:
            prio = g + _h(node, symptoms)  # 手工 A*：固定长度 h，同分按入队次序
        seq[0] += 1
        frontier.append((prio, seq[0], node, path))

    frontier = []
    push(frontier, start, [start], 0)
    found = None
    state = "unknown"
    deferred = []          # 可恢复剪枝的暂存区
    dead = set()

    while frontier or (prune == "recoverable" and deferred):
        if not frontier:
            # 恢复阶段：重新给暂存状态一次机会
            frontier, deferred = deferred, []
            c.recovered += len(frontier)
            trace.append({"kind": "recover", "count": len(frontier)})
        if c.expanded >= budget:
            state = "unknown"
            break
        frontier.sort(key=lambda t: (t[0], t[1]) if method != "bfs" else (t[0], t[1]))
        prio, _, node, path = frontier.pop(0)
        if node in dead:
            continue
        c.expanded += 1
        ntype = NODES[node]["type"]
        trace.append({"kind": "expand", "node": node, "label": node_label(node),
                      "depth": len(path) - 1, "type": ntype, "budget_left": budget - c.expanded})
        if _goal(node, symptoms):
            found = path
            state = "found"
            break
        if ntype == "病害":
            ok, missing = consistency(node, symptoms)
            if not ok:
                c.pruned += 1
                trace.append({"kind": "prune", "from": node, "node": node,
                              "label": node_label(node), "reason": "必要观察未支持",
                              "missing": [node_label(m) for m in missing]})
                continue
        # 展开
        edges = OUT.get(node, [])
        if not edges:
            continue
        for e in edges:
            c.edge_checks += 1
            nxt = e["to"]
            if nxt in path:
                continue
            if NODES[nxt]["type"] == "建议":
                parents = [e2["from"] for e2 in IN.get(nxt, []) if e2["rel"] == "建议"]
                if parents and consistency(parents[0], symptoms)[0]:
                    found = path + [nxt]
                    trace.append({"kind": "goal", "node": nxt, "label": node_label(nxt)})
                    break
            if prune in ("permanent", "recoverable"):
                h = _h(nxt, symptoms)
                if h >= 3 and NODES[nxt]["type"] != "建议":
                    c.pruned += 1
                    if prune == "permanent":
                        dead.add(nxt)
                    else:
                        seq[0] += 1
                        deferred.append((h, seq[0], nxt, path + [nxt]))
                    trace.append({"kind": "prune", "from": node, "node": nxt,
                                  "label": node_label(nxt), "reason": "剪枝阈值"})
                    continue
            push(frontier, nxt, path + [nxt], len(path))
        if found:
            break

    if found is not None:
        state = "found"
    elif c.expanded >= budget and (frontier or deferred):
        state = "unknown"
    else:
        state = "unsupported"
    edges_path = []
    if found:
        for a, b in zip(found, found[1:]):
            for e in OUT.get(a, []):
                if e["to"] == b:
                    edges_path.append({"from": a, "to": b, "rel": e["rel"],
                                       "src": str(e["src"]).split(" ")[0],
                                       "src_title": _src_title(str(e["src"]).split(" ")[0])})
                    break
    return {
        "method": method, "budget": budget, "prune": prune, "weights": list(weights),
        "state": state, "path": found or [], "path_labels": [node_label(n) for n in (found or [])],
        "path_edges": edges_path, "trace": trace, **c.as_dict(),
        "explanation": {
            "found": "在预算内找到满足全部观察的病害及其建议路径",
            "unsupported": "队列已穷尽：现有知识库中没有与全部观察一致的病害（无支持）",
            "unknown": "预算耗尽但仍有未展开分支：不能据此认为知识库无支持",
        }[state],
    }


def _src_title(src):
    for s in KG["sources"]:
        if s.startswith(src + " ") or s.startswith(src):
            return s
    return src


# --------------------------------------------------------------------------
# 批量评测与遗传调参
# --------------------------------------------------------------------------
def _answer_ok(question, result):
    """命中判据：找到的建议节点，其父病害与全部已观察症状一致（允许多个病害同时一致）。"""
    if result["state"] != "found" or not result["path"]:
        return False
    advice = result["path"][-1]
    parents = [e["from"] for e in IN.get(advice, []) if e["rel"] == "建议"]
    return bool(parents) and consistency(parents[0], question["symptoms"])[0]


def batch(questions, method="astar_manual", budget=5, weights=(1.0, 1.0, 0.0), prune="none"):
    ans = [q for q in questions if q["answerable"]]
    uns = [q for q in questions if not q["answerable"]]
    hit = 0
    exhaust = 0
    exp_sum = edge_sum = 0
    for q in ans:
        r = search(q["crop"], q["symptoms"], method=method, budget=budget, weights=weights, prune=prune)
        if r["state"] == "found" and _answer_ok(q, r):
            hit += 1
        exp_sum += r["expanded"]
        edge_sum += r["edge_checks"]
    for q in uns:
        r = search(q["crop"], q["symptoms"], method=method, budget=budget, weights=weights, prune=prune)
        if r["state"] == "unsupported":
            exhaust += 1
        exp_sum += r["expanded"]
        edge_sum += r["edge_checks"]
    n = len(ans) + len(uns)
    return {
        "method": method, "budget": budget, "n": n, "n_answerable": len(ans), "n_unanswerable": len(uns),
        "hit_rate": round(hit / len(ans) * 100, 2) if ans else 0.0,
        "exhaust_rate": round(exhaust / len(uns) * 100, 2) if uns else 0.0,
        "mean_expanded": round(exp_sum / n, 2), "mean_edge_checks": round(edge_sum / n, 2),
    }


def ga_tune(questions, generations=8, population=8, seed=7):
    """在离散权重网格上做小规模遗传搜索：适应度 = 命中率 - 0.02×平均边检查。"""
    rnd = random.Random(seed)
    grid = [0.0, 0.5, 1.0, 1.5]
    pop = [tuple(rnd.choice(grid) for _ in range(3)) for _ in range(population)]
    history = []

    def fitness(w):
        r = batch(questions, method="ga", budget=5, weights=w)
        return r["hit_rate"] / 100.0 - 0.02 * r["mean_edge_checks"], r

    for g in range(generations):
        scored = []
        for w in pop:
            f, r = fitness(w)
            scored.append((f, w, r))
        scored.sort(key=lambda t: -t[0])
        history.append({"gen": g + 1, "best_fitness": round(scored[0][0], 4), "best_weights": list(scored[0][1])})
        elite = [t[1] for t in scored[:2]]
        newpop = list(elite)
        while len(newpop) < population:
            a, b = rnd.sample(elite, 2) if len(elite) >= 2 else (elite[0], elite[0])
            child = tuple(a[i] if rnd.random() < 0.5 else b[i] for i in range(3))
            if rnd.random() < 0.3:
                i = rnd.randrange(3)
                child = tuple(rnd.choice(grid) if j == i else child[j] for j in range(3))
            newpop.append(child)
        pop = newpop
    f, w, r = max(((fitness(w)[0], w, fitness(w)[1]) for w in pop), key=lambda t: t[0])
    return {"best_weights": list(w), "best_fitness": round(f, 4), "result": r, "history": history}


if __name__ == "__main__":
    qs = build_questions()
    print("演示题库：%d 题（可答 %d / 不支持 %d）" % (len(qs), sum(1 for q in qs if q["answerable"]),
                                                sum(1 for q in qs if not q["answerable"])))
    for m in ("bfs", "astar_manual", "astar_learned", "mcts"):
        pass
    for m, w in [("bfs", (0, 0, 0)), ("astar_manual", (0, 0, 0)), ("learned", (1, 1, 0)), ("mcts", (0, 0, 0))]:
        print(m, batch(qs, method=m, budget=5, weights=w))
    for b in (2, 3, 5, 12):
        r = batch(qs, method="astar_manual", budget=b)
        print("budget", b, "hit", r["hit_rate"], "exhaust", r["exhaust_rate"])
