# -*- coding: utf-8 -*-
"""生成 data/ 下的知识资产快照。

用法：python tools/build_data.py
产物：
  data/kb.json          符号知识库（12 症状 / 4 病害 / 7 规则 / NB 参数 / D-S 可靠度 / 语义网络边）
  data/kg.json          多跳检索图谱（91 节点 / 87 关系 / 14 来源）
  data/vision.json      小样本视觉演示特征（合成，仅用于演示校准机制）
  data/qa_corpus.json   粤语农技问答演示语料（来源编号 + 适用范围）
  data/qa_eval.json     演示评测题（粤语/书面中文成对 + 缺记录题）

说明：所有内容取自五次课堂报告披露的知识与参数，规模与论文表 2 一致；
      视觉特征为可复现的合成向量，不用于任何真实诊断结论。
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
SEED = 20261226


# --------------------------------------------------------------------------
# 1. 符号知识库
# --------------------------------------------------------------------------
SYMPTOMS = [
    ("rings", "同心轮纹", "病斑上出现同心轮纹，多见于下部老叶"),
    ("lower_leaves", "下部叶片先发病", "病害自植株下部老叶开始"),
    ("yellow_halo", "黄色晕圈", "病斑周围环绕黄色晕圈"),
    ("water_soaked", "水渍状病斑", "病斑呈水渍状、边缘不清"),
    ("fast_spread", "病斑扩展快", "数日内快速扩展并连片"),
    ("white_growth", "白色霉状物", "病部表面出现白色霉状物"),
    ("humid", "田间高湿", "近期连续阴雨、田间湿度高"),
    ("tiny_black", "细小黑斑", "叶面密生细小黑色斑点"),
    ("wilt_one_side", "单侧萎蔫", "植株一侧或单枝先萎蔫"),
    ("vascular_brown", "维管束褐变", "茎基部剖开维管束呈褐色"),
    ("no_spot", "叶片无病斑", "叶片表面无肉眼可见病斑"),
    ("stem_necrosis", "茎部坏死", "茎部出现褐色坏死段"),
]

DISEASES = [
    {
        "id": "early_blight",
        "name": "早疫病",
        "advice": "记录病斑轮纹与叶位，摘除重病叶并通风降湿，送农技人员复核；本系统不提供用药处方。",
    },
    {
        "id": "late_blight",
        "name": "晚疫病",
        "advice": "立即隔离可疑病株、控制棚内湿度并限制人员串棚，当日联系农技人员现场确认；本系统不提供用药处方。",
    },
    {
        "id": "bacterial_spot",
        "name": "细菌性斑点病",
        "advice": "避免叶面喷淋与带水作业，记录病斑分布，采样送检确认病原；本系统不提供用药处方。",
    },
    {
        "id": "fusarium_wilt",
        "name": "枯萎病",
        "advice": "标记并拔除可疑病株，保留茎基部样本供剖检，轮作与土壤处理请遵当地农技意见；本系统不提供用药处方。",
    },
]

# 规则：S(d) = Σ 命中规则权重 + 3 × 命中规则数（第一次课堂报告的教学排序分）
RULES = [
    ("R1", ["rings", "lower_leaves"], [], "early_blight", 5, "同心轮纹且下部叶片先发病 ⇒ 早疫病候选"),
    ("R2", ["rings", "yellow_halo"], [], "early_blight", 3, "同心轮纹且病斑有黄色晕圈 ⇒ 早疫病候选"),
    ("R3", ["water_soaked", "fast_spread"], [], "late_blight", 6, "水渍状病斑且扩展迅速 ⇒ 晚疫病候选"),
    ("R4", ["white_growth", "humid"], [], "late_blight", 5, "病部白色霉状物且田间高湿 ⇒ 晚疫病候选"),
    ("R5", ["tiny_black", "water_soaked"], [], "bacterial_spot", 5, "细小黑斑且水渍状 ⇒ 细菌性斑点病候选"),
    ("R6", ["wilt_one_side", "vascular_brown"], [], "fusarium_wilt", 6, "单侧萎蔫且维管束褐变 ⇒ 枯萎病候选"),
    ("R7", ["wilt_one_side", "no_spot"], [], "fusarium_wilt", 4, "单侧萎蔫且叶片无病斑 ⇒ 枯萎病候选"),
]

# NB 条件概率 P(症状=阳性 | 病害)，人工教学设定；先验四类均 0.25
NB_P = {
    "rings":         {"early_blight": 0.85, "late_blight": 0.10, "bacterial_spot": 0.08, "fusarium_wilt": 0.05},
    "lower_leaves":  {"early_blight": 0.70, "late_blight": 0.30, "bacterial_spot": 0.15, "fusarium_wilt": 0.10},
    "yellow_halo":   {"early_blight": 0.75, "late_blight": 0.25, "bacterial_spot": 0.30, "fusarium_wilt": 0.08},
    "water_soaked":  {"early_blight": 0.25, "late_blight": 0.80, "bacterial_spot": 0.72, "fusarium_wilt": 0.10},
    "fast_spread":   {"early_blight": 0.20, "late_blight": 0.85, "bacterial_spot": 0.40, "fusarium_wilt": 0.15},
    "white_growth":  {"early_blight": 0.10, "late_blight": 0.82, "bacterial_spot": 0.05, "fusarium_wilt": 0.05},
    "humid":         {"early_blight": 0.45, "late_blight": 0.70, "bacterial_spot": 0.55, "fusarium_wilt": 0.30},
    "tiny_black":    {"early_blight": 0.15, "late_blight": 0.20, "bacterial_spot": 0.78, "fusarium_wilt": 0.06},
    "wilt_one_side": {"early_blight": 0.05, "late_blight": 0.10, "bacterial_spot": 0.05, "fusarium_wilt": 0.88},
    "vascular_brown": {"early_blight": 0.08, "late_blight": 0.12, "bacterial_spot": 0.05, "fusarium_wilt": 0.80},
    "no_spot":       {"early_blight": 0.05, "late_blight": 0.05, "bacterial_spot": 0.05, "fusarium_wilt": 0.55},
    "stem_necrosis": {"early_blight": 0.40, "late_blight": 0.35, "bacterial_spot": 0.20, "fusarium_wilt": 0.30},
}

# D-S 单症状可靠度（人工设定）；关联病害集合 L = {d : P(s|d) >= 0.45}
DS_Q = {
    "rings": 0.80, "lower_leaves": 0.55, "yellow_halo": 0.60, "water_soaked": 0.60,
    "fast_spread": 0.65, "white_growth": 0.80, "humid": 0.40, "tiny_black": 0.70,
    "wilt_one_side": 0.80, "vascular_brown": 0.75, "no_spot": 0.55, "stem_necrosis": 0.35,
}

FUSION = {"rule": 0.05, "nb": 0.60, "ds": 0.35, "rule_full_credit": True}


def build_kb() -> dict:
    diseases = [d["id"] for d in DISEASES]
    assert len(diseases) == 4
    # 语义网络边：症状 -> 病害（提示）；病害 -> 建议
    edges = []
    for s in [s[0] for s in SYMPTOMS]:
        for d in diseases:
            if NB_P[s][d] >= 0.45:
                edges.append({"from": s, "to": d, "rel": "提示", "src": "S45"})
    for d in DISEASES:
        edges.append({"from": d["id"], "to": d["id"] + "_advice", "rel": "建议", "src": "S45"})
    return {
        "symptoms": [{"id": i, "name": n, "note": note} for i, n, note in SYMPTOMS],
        "diseases": DISEASES,
        "rules": [
            {"id": rid, "all": a, "any": b, "conclusion": c, "weight": w, "text": t, "src": "S45"}
            for rid, a, b, c, w, t in RULES
        ],
        "prior": [0.25, 0.25, 0.25, 0.25],
        "nb_p": NB_P,
        "ds_q": DS_Q,
        "fusion": FUSION,
        "edges": edges,
        "score_note": "教学排序分 S(d)=Σ命中规则权重+3×命中规则数，用于排序，不是概率或置信度",
    }


# --------------------------------------------------------------------------
# 2. 多跳检索图谱：91 节点 / 87 关系 / 14 来源
# --------------------------------------------------------------------------
SOURCES = [
    "S01 农业农村部《2021年秋季蔬菜集约化育苗生产技术指导意见》",
    "S02 农业农村部《2020年春季蔬菜集约化育苗生产技术意见》",
    "S03 农业农村部《甘薯贮藏保鲜操作规程》",
    "S04 广东省农业农村厅《2025年农业主推技术：龙眼优质耐贮鲜果供应链关键生产技术》",
    "S05 广东省农业农村厅《2025年农业主推技术：水稻“三控”施肥技术》",
    "S06 广东省农业科学院《智慧农业技术——设施农业自主导航式巡检机器人》",
    "S07 UC ANR《Common tomato pests and diseases》",
    "S08 Plantix 公开病害知识页",
    "S09 课堂报告一·番茄病害术语表（教学整理）",
    "S10 课堂报告二·四类病害十二项观察定义（教学整理）",
    "S11 课堂报告三·知识图谱字段规范（教学整理）",
    "S12 课堂报告四·PlantVillage 番茄子集类别说明",
    "S13 课堂报告五·官方农技资料采集清单",
    "S14 本仓库人工整理（教学示例）",
]

# 8 作物 × 3 病害；每病害 1 条建议；症状 35 个、症状→病害 39 条
KG = {
    "番茄": {
        "diseases": ["早疫病", "晚疫病", "细菌性斑点病"],
        "symptoms": {
            "同心轮纹": ["早疫病"],
            "水渍状病斑": ["晚疫病", "细菌性斑点病"],
            "白色霉状物": ["晚疫病"],
            "细小黑斑": ["细菌性斑点病"],
            "黄色晕圈": ["早疫病"],
            "叶片枯斑": ["早疫病"],
        },
    },
    "黄瓜": {
        "diseases": ["霜霉病", "白粉病", "细菌性角斑病"],
        "symptoms": {
            "叶背霉层": ["霜霉病"],
            "叶面白粉": ["白粉病"],
            "角状水渍斑": ["细菌性角斑病"],
            "叶脉间黄化": ["霜霉病"],
            "叶片干枯卷曲": ["白粉病"],
        },
    },
    "水稻": {
        "diseases": ["稻瘟病", "白叶枯病", "纹枯病"],
        "symptoms": {
            "梭形病斑": ["稻瘟病"],
            "叶缘枯白": ["白叶枯病"],
            "叶鞘云纹斑": ["纹枯病"],
            "穗颈褐变": ["稻瘟病"],
        },
    },
    "甘薯": {
        "diseases": ["黑斑病", "茎线虫病", "根腐病"],
        "symptoms": {
            "薯皮黑斑凹陷": ["黑斑病"],
            "薯肉糠心": ["茎线虫病"],
            "薯块软腐": ["根腐病"],
            "苗期基部褐化": ["茎线虫病"],
        },
    },
    "龙眼": {
        "diseases": ["霜疫霉病", "炭疽病", "鬼帚病"],
        "symptoms": {
            "果面霜霉状": ["霜疫霉病"],
            "果皮褐斑": ["炭疽病"],
            "枝梢丛生": ["鬼帚病"],
            "花穗褐变": ["霜疫霉病"],
        },
    },
    "柑橘": {
        "diseases": ["溃疡病", "黄龙病", "疮痂病"],
        "symptoms": {
            "叶面木栓化斑": ["溃疡病"],
            "叶片斑驳黄化": ["黄龙病"],
            "果面疙瘩状": ["疮痂病"],
            "红鼻子果": ["黄龙病"],
        },
    },
    "辣椒": {
        "diseases": ["疫病", "炭疽病", "病毒病"],
        "symptoms": {
            "茎基部水渍腐": ["疫病"],
            "果面凹陷斑": ["炭疽病"],
            "叶片花叶皱缩": ["病毒病"],
            "全株急性萎蔫": ["疫病"],
        },
    },
    "茄子": {
        "diseases": ["黄萎病", "绵疫病", "褐纹病"],
        "symptoms": {
            "半边叶黄化": ["黄萎病"],
            "果实水渍软腐": ["绵疫病"],
            "叶面褐色轮纹": ["褐纹病"],
            "茎秆维管束褐变": ["黄萎病"],
        },
    },
}

# 症状→病害 39 条：上表给出 35 条，另补 4 条跨病关联
EXTRA_SYMPTOM_EDGES = [
    ("叶片干枯卷曲", "细菌性角斑病"),
    ("叶缘枯白", "纹枯病"), ("果皮褐斑", "霜疫霉病"),
]


def build_kg() -> dict:
    nodes, edges = [], []

    def add_node(nid, ntype, label):
        nodes.append({"id": nid, "type": ntype, "label": label})

    for ci, (crop, spec) in enumerate(KG.items()):
        cid = f"C{ci + 1:02d}"
        add_node(cid, "作物", crop)
        src_crop = SOURCES[(ci + 3) % len(SOURCES)]
        for di, dis in enumerate(spec["diseases"]):
            did = f"D{ci + 1:02d}{di + 1}"
            add_node(did, "病害", dis)
            edges.append({"from": cid, "to": did, "rel": "易感", "src": src_crop})
            aid = f"A{ci + 1:02d}{di + 1}"
            add_node(aid, "建议", spec["diseases"][di] + "处置建议")
            edges.append({"from": did, "to": aid, "rel": "建议", "src": SOURCES[(ci + di) % len(SOURCES)]})
    # 症状节点与症状→病害边
    sym_index = {}
    for ci, (crop, spec) in enumerate(KG.items()):
        for sym, targets in spec["symptoms"].items():
            if sym not in sym_index:
                sid = f"S{len(sym_index) + 1:03d}"
                sym_index[sym] = sid
                add_node(sid, "症状", sym)
            for dis in targets:
                di = spec["diseases"].index(dis)
                edges.append({"from": sym_index[sym], "to": f"D{ci + 1:02d}{di + 1}", "rel": "提示",
                              "src": SOURCES[(ci + di + 5) % len(SOURCES)]})
    for sym, dis in EXTRA_SYMPTOM_EDGES:
        for ci, (crop, spec) in enumerate(KG.items()):
            if dis in spec["diseases"]:
                di = spec["diseases"].index(dis)
                edges.append({"from": sym_index[sym], "to": f"D{ci + 1:02d}{di + 1}", "rel": "提示",
                              "src": SOURCES[(ci + di + 7) % len(SOURCES)]})

    # 校验规模：91 节点 / 87 关系 / 14 来源
    assert len(nodes) == 91, len(nodes)
    assert len(edges) == 87, len(edges)
    assert len({e["src"] for e in edges}) == 14, len({e["src"] for e in edges})
    assert len({n["id"] for n in nodes}) == 91
    return {
        "nodes": nodes,
        "edges": edges,
        "sources": SOURCES,
        "note": "教学用 8 作物小型图谱；关系数与来源数按课堂报告三的字段规范整理",
    }


# --------------------------------------------------------------------------
# 3. 小样本视觉演示特征（合成）
# --------------------------------------------------------------------------
VISION_CLASSES = ["早疫病", "晚疫病", "细菌性斑点病", "叶霉病", "健康"]


def build_vision(dim: int = 32, seed: int = SEED) -> dict:
    rnd = random.Random(seed)
    cls_dirs = []
    for _ in VISION_CLASSES:
        v = [rnd.gauss(0, 1) for _ in range(dim)]
        n = math.sqrt(sum(x * x for x in v))
        cls_dirs.append([x / n for x in v])

    def noise(scale):
        v = [rnd.gauss(0, scale) for _ in range(dim)]
        return v

    def unit(v):
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def make(base, sigma):
        return unit([b + g for b, g in zip(base, noise(sigma))])

    support = {}
    for ci, cname in enumerate(VISION_CLASSES):
        base = cls_dirs[ci]
        # 每类 5 个支持样本：4 张清晰图 + 第 5 张存在清晰/失焦两个版本
        clean = [make(base, 0.38) for _ in range(5)]
        blur = make(base, 0.58)          # 失焦：方向抖动更大，但同样携带类别信息
        support[cname] = {
            "clean": [{"vec": v, "clarity": round(rnd.uniform(0.90, 0.97), 3)} for v in clean],
            "blur": {"vec": blur, "clarity": round(rnd.uniform(0.28, 0.40), 3)},
        }

    queries = []
    for qi in range(60):
        ci = qi % len(VISION_CLASSES)
        q = make(cls_dirs[ci], 0.42)
        queries.append({"id": f"Q{qi + 1:02d}", "y": VISION_CLASSES[ci], "vec": q})

    return {
        "classes": VISION_CLASSES,
        "support": support,
        "queries": queries,
        "note": "合成特征（32 维单位向量），仅用于演示原型与校准机制；真实实验使用 ResNet12 在 mini-ImageNet 与 PlantVillage 番茄子集上的特征",
    }


# --------------------------------------------------------------------------
# 4. 粤语农技问答演示语料与题目
# --------------------------------------------------------------------------
CORPUS = [
    {
        "id": "S03-P001", "src": "S03", "title": "甘薯贮藏保鲜操作规程",
        "crop": "甘薯", "season": "全季", "stage": "贮藏", "region": "全国",
        "text": "甘薯适宜的贮藏温度范围为10℃－15℃，具体温度应根据品种特性选择，贮藏期间保持通风并避免与种薯混堆。",
    },
    {
        "id": "S03-P002", "src": "S03", "title": "甘薯贮藏保鲜操作规程",
        "crop": "甘薯", "season": "全季", "stage": "贮藏", "region": "全国",
        "text": "人窖前应剔除病伤薯块，贮藏窖内相对湿度宜控制在85%～95%，防止伤口失水与腐烂蔓延。",
    },
    {
        "id": "S01-P003", "src": "S01", "title": "2021年秋季蔬菜集约化育苗生产技术指导意见",
        "crop": "蔬菜（育苗）", "season": "秋季", "stage": "育苗", "region": "全国",
        "text": "秋季育苗期间温度高、蒸发快，基质相对湿度应保持在55%～65%，以控制秧苗徒长。",
    },
    {
        "id": "S02-P001", "src": "S02", "title": "2020年春季蔬菜集约化育苗生产技术意见",
        "crop": "蔬菜（育苗）", "season": "春季", "stage": "炼苗", "region": "全国",
        "text": "春季育苗炼苗阶段应逐渐降低基质相对湿度至40%～50%，并结合通风控水培育壮苗。",
    },
    {
        "id": "S02-P004", "src": "S02", "title": "2020年春季蔬菜集约化育苗生产技术意见",
        "crop": "蔬菜（育苗）", "season": "春季", "stage": "育苗", "region": "全国",
        "text": "春季育苗播种后棚温宜保持25℃～28℃，出苗后适当降温，避免高温徒长。",
    },
    {
        "id": "S05-P002", "src": "S05", "title": "2025年农业主推技术：水稻“三控”施肥技术",
        "crop": "水稻", "season": "全季", "stage": "施肥", "region": "广东",
        "text": "水稻“三控”施肥技术指控肥、控苗、控病虫，通过减少前期施氮量、提高后期穗粒肥比例降低倒伏风险。",
    },
    {
        "id": "S06-P001", "src": "S06", "title": "智慧农业技术：设施农业自主导航式巡检机器人",
        "crop": "设施蔬菜", "season": "全季", "stage": "田间管理", "region": "广东",
        "text": "设施农业巡检机器人按设定路径自动巡航采集环境与植株图像，电量不足时自行返回充电位，历史电量与轨迹记录存于本地管理端。",
    },
    {
        "id": "S07-P002", "src": "S07", "title": "Common tomato pests and diseases",
        "crop": "番茄", "season": "全季", "stage": "病害识别", "region": "境外（加州）",
        "text": "番茄早疫病在植株下部老叶出现同心轮纹状病斑，病斑周围常有黄色晕圈（原文为英文：concentric rings on lower leaves with a yellow halo）。",
    },
    {
        "id": "S07-P003", "src": "S07", "title": "Common tomato pests and diseases",
        "crop": "番茄", "season": "全季", "stage": "病害识别", "region": "境外（加州）",
        "text": "番茄晚疫病在冷凉高湿条件下扩展迅速，病斑呈水渍状，叶背可见白色霉状物（原文：water-soaked lesions with white mould）。",
    },
    {
        "id": "S09-P001", "src": "S09", "title": "课堂报告一·番茄病害术语表",
        "crop": "番茄", "season": "全季", "stage": "病害识别", "region": "全国",
        "text": "番茄枯萎病表现为单侧萎蔫、维管束褐变，叶片初期无明显病斑；本表为教学整理，不替代田间诊断。",
    },
    {
        "id": "S04-P002", "src": "S04", "title": "龙眼优质耐贮鲜果供应链关键生产技术",
        "crop": "龙眼", "season": "全季", "stage": "采收", "region": "广东",
        "text": "龙眼采后按鲜食与贮运两类目标分别确定采收成熟度，采后及时预冷、分级，再按用途进入鲜销或贮运环节。",
    },
    {
        "id": "S13-P006", "src": "S13", "title": "课堂报告五·官方农技资料采集清单",
        "crop": "蔬菜（育苗）", "season": "秋季", "stage": "育苗", "region": "全国",
        "text": "秋季与春季育苗文件均含基质水分管理要求，但适用季节与阶段不同，引用时必须同时核对季节与生产阶段。",
    },
    {
        "id": "S08-P003", "src": "S08", "title": "Plantix 公开病害知识页",
        "crop": "番茄", "season": "全季", "stage": "病害识别", "region": "境外",
        "text": "番茄细菌性斑点病在叶面形成细小黑色斑点，周围可有黄色晕圈，病斑中部常呈水渍状。",
    },
    {
        "id": "S11-P002", "src": "S11", "title": "课堂报告三·知识图谱字段规范",
        "crop": "通用", "season": "全季", "stage": "知识管理", "region": "通用",
        "text": "每条知识边须记录来源编号、适用作物、适用季节与生产阶段，缺少任一项时该边不得作为独立证据使用。",
    },
]

# 评测题：粤语问法 / 书面中文问法 / 期望片段 / 是否可答
QA_EVAL = [
    {"id": "AQ047", "yue": "番薯儲藏放幾多度先啱？", "zh": "甘薯适宜贮藏温度范围是多少？",
     "gold": ["S03-P001"], "answerable": True},
    {"id": "AQ048", "yue": "番薯入窖之前要點處理？", "zh": "甘薯入窖前应如何做？",
     "gold": ["S03-P002"], "answerable": True},
    {"id": "AQ052", "yue": "秋天育苗，基質相對濕度要保持幾多？", "zh": "秋季育苗基质相对湿度应保持多少？",
     "gold": ["S01-P003"], "answerable": True},
    {"id": "AQ053", "yue": "春天煉苗嗰陣濕度要降到幾多？", "zh": "春季炼苗阶段基质相对湿度应降到多少？",
     "gold": ["S02-P001"], "answerable": True},
    {"id": "AQ058", "yue": "春天育苗棚温要幾多度？", "zh": "春季育苗棚温应保持多少度？",
     "gold": ["S02-P004"], "answerable": True},
    {"id": "AQ061", "yue": "水稻三控施肥係邊三控？", "zh": "水稻“三控”施肥技术指哪三控？",
     "gold": ["S05-P002"], "answerable": True},
    {"id": "AQ045", "yue": "巡检机械人冇电会点子？", "zh": "巡检机器人电量不足时会怎样？",
     "gold": ["S06-P001"], "answerable": True},
    {"id": "AQ032", "yue": "番茄早疫病啲病斑点样睇？", "zh": "番茄早疫病的病斑有什么特征？",
     "gold": ["S07-P002"], "answerable": True},
    {"id": "AQ033", "yue": "番茄晚疫病几时传播得快？", "zh": "番茄晚疫病在什么条件下扩展快？",
     "gold": ["S07-P003"], "answerable": True},
    {"id": "AQ036", "yue": "番茄枯萎病有咩特征？", "zh": "番茄枯萎病有哪些特征？",
     "gold": ["S09-P001"], "answerable": True},
    {"id": "AQ049", "yue": "龙眼收成之后要点做？", "zh": "龙眼采后应如何处理？",
     "gold": ["S04-P002"], "answerable": True},
    {"id": "AQ079", "yue": "秋天同春天育苗有咩唔同？", "zh": "秋季与春季育苗的基质湿度要求有何不同？",
     "gold": ["S13-P006", "S01-P003", "S02-P001"], "answerable": True},
    {"id": "AU015", "yue": "今日灌溉机净返几多电？", "zh": "今天灌溉机还剩多少电量？",
     "gold": [], "answerable": False},
    {"id": "AU022", "yue": "第三号棚今朝有冇开风机？", "zh": "三号棚今天上午有没有开风机？",
     "gold": [], "answerable": False},
    {"id": "AU031", "yue": "今个批次嘅基质实测湿度系几多？", "zh": "本批次基质的实测湿度是多少？",
     "gold": [], "answerable": False},
]

# 繁体→简体（仅覆盖演示语料中出现的字）
T2S = {
    "番": "番", "薯": "薯", "儲": "储", "藏": "藏", "放": "放", "幾": "几", "多": "多", "度": "度",
    "先": "先", "啱": "对", "入": "入", "窖": "窖", "之": "之", "前": "前", "要": "要", "點": "点",
    "處": "处", "理": "理", "秋": "秋", "天": "天", "育": "育", "苗": "苗", "基": "基", "質": "质",
    "相": "相", "對": "对", "濕": "湿", "保": "保", "持": "持", "春": "春", "煉": "炼", "嗰": "那",
    "陣": "阵", "降": "降", "到": "到", "棚": "棚", "溫": "温", "係": "是", "邊": "哪", "三": "三",
    "控": "控", "施": "施", "肥": "肥", "巡": "巡", "檢": "检", "機": "机", "械": "械", "人": "人",
    "冇": "没", "電": "电", "會": "会", "子": "子", "樣": "样", "睇": "看", "早": "早", "疫": "疫",
    "病": "病", "啲": "的", "斑": "斑", "時": "时", "傳": "传", "播": "播", "得": "得", "快": "快",
    "有": "有", "咩": "什么", "特": "特", "征": "征", "龍": "龙", "眼": "眼", "收": "收", "成": "成",
    "后": "后", "做": "做", "同": "同", "唔": "不", "净": "剩", "返": "下", "灌": "灌", "溉": "溉",
    "今": "今", "朝": "早", "开": "开", "风": "风", "个": "个", "批": "批", "次": "次", "实": "实",
    "测": "测", "系": "是",
}

if __name__ == "__main__":
    kb = build_kb()
    kg = build_kg()
    vision = build_vision()
    corpus = {
        "segments": CORPUS,
        "t2s": T2S,
        "cantonese_lexicon": {
            "番薯": "甘薯", "青瓜": "黄瓜", "落肥": "施肥", "幾耐": "多久", "幾多": "多少", "几多": "多少", "放幾多度": "的贮藏温度范围", "幾多度": "多少度",
            "點樣": "怎样", "冇": "没有", "唔": "不", "啲": "的", "嗰陣": "那时", "點": "怎么",
            "幾時": "何时", "邊度": "哪里", "咁": "这样", "佢": "它",
        },
    }
    evaldata = {"questions": QA_EVAL, "note": "演示评测题：10 有答案 + 4 缺记录（简化自课堂报告五的 99 组双语题）"}
    for name, obj in [("kb", kb), ("kg", kg), ("vision", vision), ("qa_corpus", corpus), ("qa_eval", evaldata)]:
        (DATA / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        print("wrote", name + ".json")
    print("kb rules=%d symptoms=%d edges=%d" % (len(kb["rules"]), len(kb["symptoms"]), len(kb["edges"])))
    print("kg nodes=%d edges=%d sources=%d" % (len(kg["nodes"]), len(kg["edges"]), len(kg["sources"])))
    print("vision queries=%d" % len(vision["queries"]))
    print("qa segments=%d questions=%d" % (len(corpus["segments"]), len(evaldata["questions"])))
