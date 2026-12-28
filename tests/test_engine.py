# -*- coding: utf-8 -*-
"""引擎与接口的回归测试（仅标准库）。

运行：python -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evitrust import bench, knowledge as K, qa, search, vision  # noqa: E402


class TestKnowledgeBase(unittest.TestCase):
    def test_scale(self):
        self.assertEqual(len(K.SYMPTOMS), 12)
        self.assertEqual(len(K.DISEASES), 4)
        self.assertEqual(len(K.RULES), 7)
        self.assertEqual(len(K.EDGES), 18)

    def test_rule_basis_complete(self):
        syms = set(K.SYMPTOMS)
        dis = set(K.DISEASES)
        for r in K.RULES:
            self.assertTrue(set(r["all"]) <= syms, r["id"])
            self.assertIn(r["conclusion"], dis)

    def test_early_blight_case(self):
        r = K.infer(["rings", "lower_leaves", "yellow_halo"])
        self.assertEqual([f["rule"] for f in r["rule"]["fired"]], ["R1", "R2"])
        self.assertEqual(r["candidate"]["disease"], "early_blight")
        self.assertEqual(r["candidate"]["score"], 14)

    def test_late_blight_case(self):
        r = K.infer(["water_soaked", "fast_spread", "white_growth", "humid"])
        self.assertEqual([f["rule"] for f in r["rule"]["fired"]], ["R3", "R4"])
        self.assertEqual(r["candidate"]["score"], 17)

    def test_bacterial_case(self):
        r = K.infer(["tiny_black", "water_soaked"])
        self.assertEqual([f["rule"] for f in r["rule"]["fired"]], ["R5"])
        self.assertEqual(r["candidate"]["score"], 8)

    def test_wilt_case(self):
        r = K.infer(["wilt_one_side", "vascular_brown", "no_spot"])
        self.assertEqual([f["rule"] for f in r["rule"]["fired"]], ["R6", "R7"])
        self.assertEqual(r["candidate"]["score"], 16)

    def test_single_weak_symptom_gives_no_candidate(self):
        r = K.infer(["water_soaked"])
        self.assertIsNone(r["candidate"])
        self.assertEqual(r["verdict"]["level"], "insufficient")
        self.assertTrue(r["graph_support"])          # 有关联边，但不构成候选
        self.assertIn("晚疫病", r["verdict"]["text"])

    def test_empty_input_refused(self):
        r = K.infer([])
        self.assertEqual(r["verdict"]["level"], "refuse")

    def test_unknown_symptom_rejected(self):
        with self.assertRaises(ValueError):
            K.infer(["not_a_symptom"])

    def test_state_validation(self):
        with self.assertRaises(ValueError):
            K.to_state(state=[1, 0, 0])
        with self.assertRaises(ValueError):
            K.to_state(state=[True] + [None] * 11)

    def test_agenda_checks_not_more_than_scan(self):
        st = K.to_state(["water_soaked", "fast_spread", "white_growth", "humid"])
        scan = K.forward_chain(st, "scan")
        agenda = K.forward_chain(st, "agenda")
        self.assertEqual(scan["checks"], len(K.RULES) * scan["rounds"])
        self.assertLessEqual(agenda["checks"], scan["checks"])
        self.assertEqual(scan["ranking"], agenda["ranking"])   # 检查减少不改变结论


class TestUncertainty(unittest.TestCase):
    def test_nb_normalized(self):
        r = K.nb_posterior(K.to_state(["rings"]))
        self.assertAlmostEqual(sum(r["probs"].values()), 1.0, places=6)

    def test_nb_uniform_prior_without_observation(self):
        r = K.nb_posterior(K.to_state([]))
        for p in r["probs"].values():
            self.assertAlmostEqual(p, 0.25, places=6)

    def test_nb_uses_explicit_negative(self):
        a = K.to_state(["rings"])
        b = list(a)
        b[K.SYMPTOMS.index("wilt_one_side")] = 0      # 明确未观察到萎蔫
        pa = K.nb_posterior(a)["probs"]["early_blight"]
        pb = K.nb_posterior(b)["probs"]["early_blight"]
        self.assertNotAlmostEqual(pa, pb, places=6)

    def test_ds_mass_valid(self):
        r = K.ds_combine(K.to_state(["water_soaked", "fast_spread"]), discount=True)
        self.assertFalse(r["refused"])
        self.assertAlmostEqual(sum(r["mass"].values()), 1.0, places=9)
        for d in K.DISEASES:
            self.assertLessEqual(r["belief"][d], r["plausibility"][d] + 1e-9)

    def test_ds_conflict_protection(self):
        # 同时给出指向晚疫病与枯萎病的强证据，无折扣时应出现完全冲突并拒识
        st = K.to_state(["white_growth", "wilt_one_side", "vascular_brown", "no_spot", "tiny_black"])
        r = K.ds_combine(st, discount=False)
        self.assertTrue(r["refused"])
        self.assertEqual(r["mass"], {"Θ": 1.0})
        d = K.ds_combine(st, discount=True)          # 折扣保留未知质量，覆盖得以维持
        self.assertFalse(d["refused"])

    def test_ds_discount_raises_coverage(self):
        base = K.ds_combine(K.to_state(["white_growth", "wilt_one_side"]), discount=False)
        disc = K.ds_combine(K.to_state(["white_growth", "wilt_one_side"]), discount=True)
        self.assertTrue(base["refused"])
        self.assertFalse(disc["refused"])

    def test_hybrid_components(self):
        r = K.hybrid(K.to_state(["water_soaked", "fast_spread", "white_growth", "humid"]))
        self.assertEqual(r["weights"]["rule"], 0.05)
        self.assertAlmostEqual(sum(r["weights"][k] for k in ("rule", "nb", "ds")), 1.0)
        top = r["ranking"][0]
        self.assertEqual(top["disease"], "late_blight")

    def test_hybrid_without_rule_differs(self):
        st = K.to_state(["water_soaked", "fast_spread"])
        nb = K.nb_posterior(st)["probs"]
        ds = K.ds_combine(st)["belief"]
        h = K.hybrid(st)["scores"]
        for d in K.DISEASES:
            base = 0.60 * nb[d] + 0.35 * ds[d]
            self.assertAlmostEqual(h[d] - base, 0.05 if d in K.forward_chain(st)["scores"] else 0.0, places=9)

    def test_graph_advice_path(self):
        r = K.infer(["water_soaked", "fast_spread", "white_growth", "humid"])
        path = r["advice_paths"][0]
        self.assertEqual(path["nodes"][0], "晚疫病")
        self.assertTrue(all(e["src"] for e in path["edges"]))

    def test_bfs_shortest_path(self):
        p = K.bfs_path("water_soaked", "late_blight")
        self.assertTrue(p["found"])
        self.assertEqual(len(p["path"]), 2)


class TestGraphSearch(unittest.TestCase):
    def test_kg_scale(self):
        self.assertEqual(len(search.KG["nodes"]), 91)
        self.assertEqual(len(search.KG["edges"]), 87)
        self.assertEqual(len(search.KG["sources"]), 14)
        self.assertEqual(len({n["id"] for n in search.KG["nodes"]}), 91)

    def test_question_bank(self):
        qs = search.build_questions()
        self.assertTrue(any(q["answerable"] for q in qs))
        self.assertTrue(any(not q["answerable"] for q in qs))

    def test_answerable_query_found(self):
        q = next(q for q in search.build_questions() if q["answerable"])
        r = search.search(q["crop"], q["symptoms"], method="astar_manual", budget=5)
        self.assertEqual(r["state"], "found")
        self.assertTrue(r["path_edges"])
        self.assertTrue(all(e["src"].startswith("S") for e in r["path_edges"]))

    def test_unsupported_query_exhausts(self):
        q = next(q for q in search.build_questions() if not q["answerable"])
        r = search.search(q["crop"], q["symptoms"], method="astar_manual", budget=8)
        self.assertIn(r["state"], ("unsupported", "unknown"))
        r2 = search.search(q["crop"], q["symptoms"], method="bfs", budget=8)
        self.assertEqual(r2["state"], "unsupported")

    def test_budget_exhaustion_is_not_absence(self):
        q = next(q for q in search.build_questions() if not q["answerable"])
        r = search.search(q["crop"], q["symptoms"], method="bfs", budget=1)
        self.assertEqual(r["state"], "unknown")
        self.assertIn("不能据此认为", r["explanation"])

    def test_prune_records_reason(self):
        # 番茄 + 晚疫病症状：BFS 先展开早疫病，将因“必要观察未支持”被剪枝
        r = search.search("C01", ["S002", "S003"], method="bfs", budget=6)
        prunes = [t for t in r["trace"] if t["kind"] == "prune"]
        self.assertTrue(prunes)
        self.assertTrue(all(t["reason"] in ("必要观察未支持", "剪枝阈值") for t in prunes))

    def test_learned_scoring_costs_more_edges(self):
        qs = search.build_questions()
        base = search.batch(qs, method="astar_manual", budget=5)
        learned = search.batch(qs, method="learned", budget=5, weights=(1.0, 1.0, 0.0))
        self.assertEqual(base["hit_rate"], learned["hit_rate"])
        self.assertGreater(learned["mean_edge_checks"], base["mean_edge_checks"])

    def test_recoverable_prune_restores_states(self):
        q = next(q for q in search.build_questions() if q["answerable"])
        r = search.search(q["crop"], q["symptoms"], method="astar_manual", budget=8,
                          prune="recoverable")
        self.assertIn(r["state"], ("found", "unknown"))
        self.assertGreaterEqual(r["recovered"], 0)

    def test_ga_returns_weights(self):
        qs = search.build_questions()[:12]
        out = search.ga_tune(qs, generations=3, population=4)
        self.assertEqual(len(out["best_weights"]), 3)
        self.assertTrue(0.0 <= out["best_fitness"] <= 1.0)


class TestVisionCalibration(unittest.TestCase):
    def test_neff_and_prior_share(self):
        info4 = vision.prototypes("A")
        info5 = vision.prototypes("B")
        self.assertAlmostEqual(info4["neff"][vision.CLASSES[0]], 4.0, places=6)
        self.assertAlmostEqual(info5["neff"][vision.CLASSES[0]], 5.0, places=6)
        self.assertAlmostEqual(info5["prior_share"][vision.CLASSES[0]], 1 / 6, places=6)
        info1 = vision.prototypes("A", clarity_weight=False, calibrate=False)
        self.assertAlmostEqual(info1["prior_share"][vision.CLASSES[0]], 1 / 5, places=6)

    def test_clarity_weight_lowers_neff(self):
        a = vision.prototypes("C")["neff"][vision.CLASSES[0]]
        b = vision.prototypes("C", clarity_weight=True)["neff"][vision.CLASSES[0]]
        self.assertLess(b, a)          # 失焦图权重低，有效样本数下降

    def test_calibration_moves_prototype(self):
        raw = vision.prototypes("A", calibrate=False)["protos"]
        cal = vision.prototypes("A", calibrate=True)["protos"]
        d = sum(abs(a - b) for a, b in zip(raw[vision.CLASSES[0]], cal[vision.CLASSES[0]]))
        self.assertGreater(d, 0.0)

    def test_classify_returns_ranking(self):
        q = vision.FIX["queries"][0]
        r = vision.classify(q["vec"], "B")
        self.assertEqual(len(r["ranking"]), len(vision.CLASSES))
        self.assertAlmostEqual(sum(x["p"] for x in r["ranking"]), 1.0, places=3)


class TestQA(unittest.TestCase):
    def test_normalize_lexicon(self):
        self.assertIn("甘薯", qa.normalize("番薯儲藏放幾多度先啱？"))
        self.assertIn("多少", qa.normalize("基質相對濕度要保持幾多？"))

    def test_answerable_question_cited(self):
        r = qa.ask("番薯儲藏放幾多度先啱？")
        self.assertIn(r["status"], ("answered", "fallback"))
        self.assertIn("S03-P001", r["answer"])
        self.assertTrue(r["verify"]["pass"])

    def test_record_question_refused(self):
        r = qa.ask("今日灌溉机净返几多电？")
        self.assertEqual(r["status"], "refused")
        self.assertIn("缺记录", r["reason"])
        self.assertIn("请补充", r["answer"])

    def test_verification_blocks_wrong_number(self):
        r = qa.ask("秋天育苗，基質相對濕度要保持幾多？", tamper="number")
        self.assertIn(r["status"], ("fallback", "refused"))
        self.assertFalse(r["verify"]["pass"])
        self.assertFalse(r["verify"]["steps"][2]["pass"])

    def test_verification_blocks_wrong_season(self):
        r = qa.ask("秋天育苗，基質相對濕度要保持幾多？", tamper="season")
        self.assertFalse(r["verify"]["pass"])

    def test_verification_blocks_fake_citation(self):
        r = qa.ask("秋天育苗，基質相對濕度要保持幾多？", tamper="cite")
        self.assertFalse(r["verify"]["steps"][0]["pass"])

    def test_five_steps_present(self):
        r = qa.ask("春天煉苗嗰陣濕度要降到幾多？")
        self.assertEqual(len(r["verify"]["steps"]), 5)

    def test_evaluation_summary(self):
        ev = qa.evaluate()
        self.assertEqual(ev["answered_correct"], ev["n_answerable"])
        self.assertEqual(ev["refused_unanswerable"], ev["n_unanswerable"])

    def test_traces_available(self):
        r = qa.ask("番茄早疫病啲病斑点样睇？")
        self.assertEqual(len(r["trace"]["bm25_top"]), 5)
        self.assertTrue(r["trace"]["rerank"])


class TestMechanismCheck(unittest.TestCase):
    def test_rule_coverage_in_range(self):
        cov = bench.coverage_report(bench.gen_cases(200))
        self.assertTrue(60.0 < cov["rule_coverage_pct"] < 95.0)
        self.assertGreater(cov["ds_discounted_coverage_pct"], cov["ds_undiscounted_coverage_pct"])

    def test_scaling_reduction_matches_at_both_scales(self):
        sc = bench.rule_scaling()
        self.assertEqual(sc["rows"][0]["rules"], 7)
        self.assertEqual(sc["rows"][-1]["rules"], 280)
        self.assertGreater(sc["reduction_pct_large"], 50.0)
        self.assertAlmostEqual(sc["reduction_pct_small"], sc["reduction_pct_large"], delta=1.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
