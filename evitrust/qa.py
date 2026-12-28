# -*- coding: utf-8 -*-
"""证据校验层：低资源（粤语）农技问答的检索、重排、生成与五步事实校验。

离线演示实现：BM25（单字+二元组）+ 字符二元组向量两路检索 → RRF → 规则重排 →
模板式生成器（演示用，不含大模型）→ 五步校验（编号/引句/数值/条件/判别器支持分）→
原句回退 → 缺记录拒答。

论文第 4.5 节的幻觉率、正确率等数值由 Qwen3-1.7B 生成结果经匿名评审得到，
记录在 results/exp_qa.json；本模块的生成器可确定复现，便于逐条观察校验环节的拦截行为。
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
CORPUS = json.loads((DATA / "qa_corpus.json").read_text(encoding="utf-8"))
SEGMENTS = CORPUS["segments"]
T2S = CORPUS["t2s"]
LEX = CORPUS["cantonese_lexicon"]
TAU = 0.72                      # 判别器支持分阈值（演示设定）
RECORD_KEYS = ("今日", "今天", "今早", "今朝", "当日", "本批次", "这个批次", "该批次", "实测",
               "还剩", "剩多少", "有没有", "有没有开", "几号", "谁在", "昨天")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")


# --------------------------------------------------------------------------
# 规范化
# --------------------------------------------------------------------------
def normalize(text):
    """粤语词表替换在繁简转换之前做（保存“幾多”“點樣”等口语词形），再统一为简体。"""
    s = text.strip()
    for k in sorted(LEX, key=len, reverse=True):
        s = s.replace(k, LEX[k])
    s = "".join(T2S.get(ch, ch) for ch in s)
    return s


def strip_punct(s):
    return re.sub(r"[\s，。、；：？！,.;:?!（）()“”\"'《》\[\]【】—\-~]", "", s)


def numbers(s):
    return NUM_RE.findall(s)


def tokenize(s):
    s = strip_punct(s)
    return list(s) + [s[i:i + 2] for i in range(len(s) - 1)]


# --------------------------------------------------------------------------
# 检索
# --------------------------------------------------------------------------
def _build_index():
    docs = []
    df = {}
    for seg in SEGMENTS:
        toks = tokenize(seg["text"] + " " + seg["title"])
        tf = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        for t in tf:
            df[t] = df.get(t, 0) + 1
        docs.append({"id": seg["id"], "tf": tf, "len": len(toks)})
    avgdl = sum(d["len"] for d in docs) / len(docs)
    return docs, df, avgdl


DOCS, DF, AVGDL = _build_index()
N = len(DOCS)


def bm25(query, k1=1.2, b=0.75):
    q = tokenize(query)
    scores = []
    for d in DOCS:
        s = 0.0
        for t in q:
            if t not in d["tf"]:
                continue
            idf = math.log(1 + (N - DF[t] + 0.5) / (DF[t] + 0.5))
            f = d["tf"][t]
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * d["len"] / AVGDL))
        scores.append((s, d["id"]))
    return scores


def _bigram_vec(text):
    s = strip_punct(text)
    v = {}
    grams = [s[i:i + 2] for i in range(len(s) - 1)] or list(s)
    for g in grams:
        v[g] = v.get(g, 0) + 1
    return v


def cosine_bigram(query):
    qv = _bigram_vec(query)
    out = []
    qn = math.sqrt(sum(x * x for x in qv.values())) or 1.0
    for seg in SEGMENTS:
        dv = _bigram_vec(seg["text"] + seg["title"])
        dn = math.sqrt(sum(x * x for x in dv.values())) or 1.0
        dot = sum(qv[g] * dv.get(g, 0) for g in qv)
        out.append((dot / (qn * dn), seg["id"]))
    return out


def rrf(rank_lists, k=60):
    agg = {}
    for lst in rank_lists:
        order = sorted(lst, key=lambda t: -t[0])
        for rank, (_, sid) in enumerate(order, start=1):
            agg[sid] = agg.get(sid, 0.0) + 1.0 / (k + rank)
    return sorted(agg.items(), key=lambda kv: -kv[1])


SEG_BY_ID = {s["id"]: s for s in SEGMENTS}


SEASONS = ("春季", "秋季", "全季")
CROPS = ("番茄", "黄瓜", "水稻", "甘薯", "龙眼", "柑橘", "辣椒", "茄子")


def _season_hit(seg_season, q):
    if seg_season == "全季":
        return 1.0, False
    hit = seg_season in q or seg_season[:1] in q
    other = [s for s in ("春季", "秋季") if s != seg_season]
    mismatch = any(o[:1] in q for o in other) and not hit
    return (1.0 if hit else 0.0), mismatch


def rerank(query, cand_ids, topk=5):
    """规则重排：作物/季节/阶段匹配加分，明确冲突减分，字面重合加分。"""
    q = normalize(query)
    rows = []
    for sid in cand_ids:
        seg = SEG_BY_ID[sid]
        f = {}
        base = seg["crop"].split("（")[0]
        if base in q or seg["crop"] in q:
            f["crop"] = 1.0
        elif seg["crop"] == "通用" or "育苗" in seg["crop"]:
            f["crop"] = 0.6
        else:
            f["crop"] = 0.2
        f["season"], season_conflict = _season_hit(seg["season"], q)
        f["stage"] = 1.0 if seg["stage"] in q else 0.5
        overlap = len(set(strip_punct(seg["text"] + seg["title"])) & set(strip_punct(q)))
        f["lexical"] = min(1.0, overlap / 14.0)
        q_crops = [c for c in CROPS if c in q]
        crop_conflict = bool(q_crops) and not any(c == base for c in q_crops) and seg["crop"] != "通用"
        f["conflict"] = 1.0 if (season_conflict or crop_conflict) else 0.0
        score = (0.30 * f["crop"] + 0.25 * f["season"] + 0.15 * f["stage"]
                 + 0.35 * f["lexical"] - 0.8 * f["conflict"])
        rows.append({"id": sid, "score": round(score, 4),
                     "features": {k: round(v, 3) for k, v in f.items()}})
    rows.sort(key=lambda r: -r["score"])
    return rows[:topk]


# --------------------------------------------------------------------------
# 生成（模板式）
# --------------------------------------------------------------------------
def draft_answer(question, top_seg):
    seg = SEG_BY_ID[top_seg]
    text = seg["text"]
    # 取与问题字符重合最高的句子作为引句
    sents = [x for x in re.split(r"(?<=[。；])", text) if x.strip()]
    q = normalize(question)
    best = max(sents, key=lambda s: len(set(strip_punct(s)) & set(strip_punct(q))))
    cond = "适用条件：%s／%s／%s。" % (seg["crop"], seg["season"], seg["stage"])
    claim = "%s%s [%s]" % (cond, best.strip(), seg["id"])
    return {"claim": claim, "quote": best.strip(), "cite": seg["id"], "condition": cond}


# --------------------------------------------------------------------------
# 五步校验
# --------------------------------------------------------------------------
def verify(claim, quote, cite, allowed_ids, question):
    steps = []
    seg = SEG_BY_ID.get(cite)
    # 1 编号是否属于本轮检索集合
    ok1 = cite in allowed_ids
    steps.append({"n": 1, "name": "编号归属", "pass": ok1,
                  "detail": "引用编号 %s %s 本轮检索结果" % (cite, "属于" if ok1 else "不属于")})
    # 2 引句长度 >= 6 且能在规范化原文中连续命中
    ok2 = seg is not None and len(strip_punct(quote)) >= 6 and strip_punct(quote) in strip_punct(seg["text"])
    steps.append({"n": 2, "name": "引句连续命中", "pass": ok2,
                  "detail": "引句 %d 字，%s原文中连续出现" % (len(strip_punct(quote)), "在" if ok2 else "未在")})
    # 3 数值一致（引用编号本身不参与数值比较）
    qnums = set(numbers(claim.split("[")[0]))
    snums = set(numbers(quote)) | set(numbers(seg["text"] if seg else ""))
    extra = sorted(qnums - snums)
    ok3 = not extra
    steps.append({"n": 3, "name": "数值一致", "pass": ok3,
                  "detail": "声明中的数值 %s %s" % (
                      "、".join(sorted(qnums)) or "（无）",
                      "均可在引句中找到" if ok3 else "有 %s 未见于引句" % "、".join(extra))})
    # 4 作物/季节/阶段条件一致
    qn = normalize(question)
    conflict = []
    note = []
    if seg:
        # 先看“声明自身”的条件表述是否与所引片段一致（防止改写把季节改错）
        if seg["season"] != "全季":
            other = "春" if seg["season"] == "秋季" else "秋"
            if other in claim.split("[")[0] and seg["season"][:1] not in claim.split("[")[0]:
                conflict.append("声明中的季节（%s）与所引片段（%s）不符" % (other + "季", seg["season"]))
        if seg["season"] != "全季":
            hit, mismatch = _season_hit(seg["season"], qn)
            if mismatch:
                conflict.append("季节（引用 %s 与问句不符）" % seg["season"])
        base = seg["crop"].split("（")[0]
        q_crops = [c for c in CROPS if c in qn]
        if seg["crop"] != "通用":
            if q_crops and base not in q_crops:
                conflict.append("作物（问 %s，引 %s）" % (q_crops[0], seg["crop"]))
            elif not q_crops and base not in qn:
                note.append("问句未指明作物，按片段适用范围（%s）作答" % seg["crop"])
    ok4 = not conflict
    steps.append({"n": 4, "name": "条件一致", "pass": ok4,
                  "detail": ("作物/季节/阶段与问句一致" + ("；" + "；".join(note) if note else ""))
                            if ok4 else "存在冲突：" + "；".join(conflict)})
    # 5 判别器支持分
    cchars = set(strip_punct(claim.split("[")[0]))
    schars = set(strip_punct(seg["text"] if seg else ""))
    char_cov = len(cchars & schars) / max(1, len(cchars))
    cbg = _bigram_vec(claim.split("[")[0])
    sbg = _bigram_vec(seg["text"] if seg else "")
    bg_cov = sum(1 for g in cbg if g in sbg) / max(1, len(cbg))
    num_cov = 1.0 if ok3 else 0.0
    support = 0.35 * char_cov + 0.35 * bg_cov + 0.30 * num_cov
    ok5 = support >= TAU
    steps.append({"n": 5, "name": "判别器支持分", "pass": ok5,
                  "detail": "支持分 %.3f（阈值 %.2f）= 0.35×字符覆盖 %.3f + 0.35×二元组覆盖 %.3f + 0.30×数值一致 %.0f"
                            % (support, TAU, char_cov, bg_cov, num_cov)})
    return {"steps": steps, "pass": all(s["pass"] for s in steps), "support": round(support, 3)}


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def ask(question, tamper=None, topk=5):
    q = normalize(question)
    record_like = any(k in q for k in RECORD_KEYS)
    bm = bm25(q)
    cb = cosine_bigram(q)
    fused = rrf([bm, cb])
    cand_ids = [sid for sid, _ in fused[:8]]
    ranked = rerank(q, cand_ids, topk=topk)
    top_ids = [r["id"] for r in ranked]
    trace = {
        "question": question, "normalized": q,
        "bm25_top": [{"id": s, "score": round(v, 3)} for v, s in sorted(bm, key=lambda t: -t[0])[:5]],
        "bigram_top": [{"id": s, "score": round(v, 3)} for v, s in sorted(cb, key=lambda t: -t[0])[:5]],
        "rrf_top": [{"id": s, "score": round(v, 4)} for s, v in fused[:8]],
        "rerank": ranked,
    }
    if record_like:
        need = [w for w in RECORD_KEYS if w in q]
        return {
            "status": "refused", "reason": "缺记录",
            "answer": "资料不足：这是需要查询具体生产记录的问题（命中关键词：%s），公开农技资料中不含该记录，"
                      "系统不作答。请补充：本批次/当日的现场记录（时间、棚号、设备编号与实测数值）。" % "、".join(need),
            "verify": {"steps": [], "pass": False, "support": 0.0},
            "trace": trace, "top_ids": top_ids,
        }
    if not ranked:
        return {"status": "refused", "reason": "无检索结果", "answer": "资料不足：未检索到相关资料。",
                "verify": {"steps": [], "pass": False, "support": 0.0}, "trace": trace, "top_ids": []}

    top = top_ids[0]
    draft = draft_answer(q, top)
    if tamper == "number":
        nums = numbers(draft["claim"])
        if nums:
            draft["claim"] = draft["claim"].replace(nums[0], str(int(float(nums[0])) + 17), 1)
    elif tamper == "season":
        draft["claim"] = draft["claim"].replace("春", "秋") if "春" in draft["claim"] else draft["claim"].replace("秋", "春")
    elif tamper == "cite":
        draft["claim"] = draft["claim"].replace("[%s]" % draft["cite"], "[S99-P001]")
        draft["cite"] = "S99-P001"

    ver = verify(draft["claim"], draft["quote"], draft["cite"], set(cand_ids), q)
    status = "answered"
    answer = draft["claim"]
    fallback = None
    if not ver["pass"]:
        # 原句回退：改写未通过但引句与条件检查通过时，用原句替换
        seg = SEG_BY_ID.get(draft["cite"])
        quote_ok = seg is not None and strip_punct(draft["quote"]) in strip_punct(seg["text"])
        cond_ok = ver["steps"][3]["pass"] if len(ver["steps"]) > 3 else False
        if quote_ok and cond_ok:
            answer = draft["quote"] + " [%s]" % draft["cite"]
            fallback = "改写未通过校验：已回退为原句引用"
            status = "fallback"
        else:
            answer = "资料不足：生成内容未通过事实校验（%s），系统不作答。" % "、".join(
                s["name"] for s in ver["steps"] if not s["pass"])
            status = "refused"
    return {"status": status, "answer": answer, "draft": draft["claim"], "fallback": fallback,
            "verify": ver, "trace": trace, "top_ids": top_ids, "tamper": tamper}


def evaluate():
    ev = json.loads((DATA / "qa_eval.json").read_text(encoding="utf-8"))["questions"]
    rows = []
    for item in ev:
        r = ask(item["yue"])
        ans_ok = r["status"] in ("answered", "fallback")
        gold_hit = any(g in r.get("answer", "") for g in item["gold"])
        rows.append({"id": item["id"], "answerable": item["answerable"], "status": r["status"],
                     "correct": bool(item["answerable"] and ans_ok and gold_hit),
                     "refused_ok": (not item["answerable"]) and r["status"] == "refused"})
    n_ans = sum(1 for x in rows if x["answerable"])
    n_un = len(rows) - n_ans
    return {
        "n": len(rows), "n_answerable": n_ans, "n_unanswerable": n_un,
        "answered_correct": sum(1 for x in rows if x["correct"]),
        "refused_unanswerable": sum(1 for x in rows if x["refused_ok"]),
        "rows": rows,
    }


if __name__ == "__main__":
    for q in ["番薯儲藏放幾多度先啱？", "秋天育苗，基質相對濕度要保持幾多？", "今日灌溉机净返几多电？"]:
        r = ask(q)
        print(q, "->", r["status"])
        print("  ", r["answer"][:110])
    print("缺记录/越权演示：", ask("秋天育苗，基質相對濕度要保持幾多？")["status"])
    print("篡改数值：", ask("秋天育苗，基質相對濕度要保持幾多？", tamper="number")["status"])
    print(evaluate())
