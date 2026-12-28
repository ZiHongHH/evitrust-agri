# -*- coding: utf-8 -*-
"""本地 Web 服务：静态前端 + JSON API（仅用标准库）。

启动：python run.py [端口]        默认 http://127.0.0.1:8000
接口：
  GET  /api/health                  健康检查（含数据规模自检）
  GET  /api/kb                      症状/病害/规则/参数
  POST /api/infer                   符号推理 + 概率 + D-S + 混合 + 语义网络路径
  GET  /api/kg                      图谱概览与检索题库
  POST /api/search                  单次多跳检索（可看逐步轨迹）
  POST /api/search/batch            同一题库上的方法对比
  GET  /api/vision                 视觉校准检视（支持集、n_eff、top3）
  POST /api/vision/inspect          指定查询样本
  GET  /api/qa/samples              演示问题（粤语/书面中文/缺记录）
  POST /api/qa/ask                  问答 + 五步校验（可注入篡改观察拦截）
  GET  /api/tables                  论文实验记录快照
"""
from __future__ import annotations

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import bench, knowledge as K, qa, search, vision

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
RESULTS = ROOT / "results"

MIME = {".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8",
        ".svg": "image/svg+xml", ".png": "image/png"}


def _tables():
    p = RESULTS / "paper_tables.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _kb_public():
    return {
        "symptoms": K.KB["symptoms"], "diseases": K.KB["diseases"], "rules": K.RULES,
        "prior": K.PRIOR, "fusion": K.FUSION, "score_note": K.KB["score_note"],
        "example_cases": [
            {"name": "晚疫病示例", "obs": ["water_soaked", "fast_spread", "white_growth", "humid"]},
            {"name": "早疫病示例", "obs": ["rings", "lower_leaves", "yellow_halo"]},
            {"name": "细菌性斑点病示例", "obs": ["tiny_black", "water_soaked"]},
            {"name": "枯萎病示例", "obs": ["wilt_one_side", "vascular_brown", "no_spot"]},
            {"name": "证据不足示例", "obs": ["water_soaked"]},
        ],
    }


def _kg_public():
    qs = search.build_questions()
    return {
        "n_nodes": len(search.KG["nodes"]), "n_edges": len(search.KG["edges"]),
        "n_sources": len(search.KG["sources"]), "sources": search.KG["sources"],
        "crops": [{"id": n["id"], "label": n["label"]} for n in search.KG["nodes"] if n["type"] == "作物"],
        "by_crop": {
            n["id"]: [
                {"disease": search.node_label(d), "disease_id": d,
                 "symptoms": [{"id": s, "label": search.node_label(s)} for s in sorted(search.symptom_support(d))]}
                for d in [e["to"] for e in search.OUT[n["id"]] if e["rel"] == "易感"]
            ]
            for n in search.KG["nodes"] if n["type"] == "作物"
        },
        "questions": qs,
        "methods": [
            {"id": "bfs", "name": "BFS"}, {"id": "astar_manual", "name": "A*（手工启发）"},
            {"id": "learned", "name": "A*（学习评分）"}, {"id": "ga", "name": "A*（遗传调参）"},
            {"id": "mcts", "name": "MCTS"},
        ],
        "prunes": ["none", "permanent", "recoverable"],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "EviTrust/1.0"

    def log_message(self, fmt, *args):      # 静默访问日志，保持终端整洁
        pass

    # ---------------- 基础响应 ----------------
    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n == 0:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return {}

    # ---------------- 路由 ----------------
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            return self._json({
                "ok": True, "knowledge": {"symptoms": len(K.SYMPTOMS), "diseases": len(K.DISEASES),
                                          "rules": len(K.RULES), "edges": len(K.EDGES)},
                "kg": {"nodes": len(search.KG["nodes"]), "edges": len(search.KG["edges"]),
                       "sources": len(search.KG["sources"])},
                "vision": {"classes": len(vision.CLASSES), "queries": len(vision.FIX["queries"])},
                "qa": {"segments": len(qa.SEGMENTS)},
            })
        if path == "/api/kb":
            return self._json(_kb_public())
        if path == "/api/kg":
            return self._json(_kg_public())
        if path == "/api/vision":
            return self._json({
                "before": vision.inspect(),
                "support": [vision.support_table(c) for c in "ABC"],
                "queries": [{"id": q["id"], "label": q["y"]} for q in vision.FIX["queries"]],
            })
        if path == "/api/qa/samples":
            ev = json.loads((qa.DATA / "qa_eval.json").read_text(encoding="utf-8"))["questions"]
            return self._json({"samples": ev, "segments": qa.SEGMENTS})
        if path == "/api/tables":
            return self._json(_tables())
        # 静态文件
        if path in ("/", "/index.html"):
            target = WEB / "index.html"
        else:
            target = (WEB / path.lstrip("/")).resolve()
            if WEB.resolve() not in target.parents:
                self._send(403, b"forbidden", "text/plain; charset=utf-8")
                return
        if target.exists() and target.is_file():
            ctype = MIME.get(target.suffix) or mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            return self._send(200, target.read_bytes(), ctype)
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self):
        path = urlparse(self.path).path
        body = self._read_json()
        try:
            if path == "/api/infer":
                if body.get("state") is not None:
                    return self._json(K.infer(state=body["state"]))
                obs = body.get("observations") or []
                if not isinstance(obs, list):
                    raise ValueError("observations 必须是症状 id 列表")
                return self._json(K.infer(observations=obs))
            if path == "/api/search":
                crop = body.get("crop")
                syms = body.get("symptoms") or []
                if crop not in {n["id"] for n in search.KG["nodes"] if n["type"] == "作物"}:
                    raise ValueError("未知作物节点")
                method = body.get("method") or "astar_manual"
                budget = int(body.get("budget") or 5)
                prune = body.get("prune") or "none"
                w = tuple(body.get("weights") or (1.0, 1.0, 0.0))
                return self._json(search.search(crop, syms, method=method, budget=budget,
                                                weights=w, prune=prune))
            if path == "/api/search/batch":
                qs = search.build_questions()
                method = body.get("method") or "astar_manual"
                budget = int(body.get("budget") or 5)
                prune = body.get("prune") or "none"
                w = tuple(body.get("weights") or (1.0, 1.0, 0.0))
                res = [search.batch(qs, method=m, budget=budget, prune=prune,
                                    weights=w if m in ("learned", "ga") else (1.0, 1.0, 0.0))
                       for m in ("bfs", "astar_manual", "learned", "mcts")]
                return self._json({"budget": budget, "n": len(qs), "rows": res})
            if path == "/api/vision/inspect":
                return self._json({"inspect": vision.inspect(body.get("query_id")),
                                   "support": vision.support_table(body.get("condition") or "C")})
            if path == "/api/qa/ask":
                q = body.get("question") or ""
                if not q.strip():
                    raise ValueError("问题不能为空")
                return self._json(qa.ask(q, tamper=body.get("tamper")))
            if path == "/api/bench/mechanism":
                return self._json({"coverage": bench.coverage_report(), "scaling": bench.rule_scaling()})
        except ValueError as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:                       # noqa: BLE001
            return self._json({"error": "内部错误：%s" % e}, 500)
        self._json({"error": "unknown endpoint"}, 404)


def serve(port=8000, host="127.0.0.1"):
    httpd = ThreadingHTTPServer((host, port), Handler)
    print("EviTrust 系统已启动：http://%s:%d" % (host, port))
    print("按 Ctrl+C 退出")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    serve()
