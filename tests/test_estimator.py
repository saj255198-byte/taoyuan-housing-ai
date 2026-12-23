import unittest
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

import estimator

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "taoyuan_rf_model.joblib"
COMPS_PATH = ROOT / "recent_comps.csv"


class TestEstimatorCore(unittest.TestCase):
    def test_infer_building_type(self):
        self.assertEqual(estimator.infer_building_type(11), estimator.BUILDING_TYPE_HIGH_RISE)
        self.assertEqual(estimator.infer_building_type(20), estimator.BUILDING_TYPE_HIGH_RISE)
        self.assertEqual(estimator.infer_building_type(10), estimator.BUILDING_TYPE_MID_RISE)
        self.assertEqual(estimator.infer_building_type(5), estimator.BUILDING_TYPE_MID_RISE)

    def test_resolve_tx_ym_caps_at_training_max(self):
        bundle = {"max_tx_ym": 202608}
        self.assertEqual(estimator.resolve_tx_ym(bundle, today=date(2026, 12, 13)), 202608)
        self.assertEqual(estimator.resolve_tx_ym(bundle, today=date(2026, 5, 1)), 202605)
        self.assertEqual(estimator.resolve_tx_ym({}, today=date(2026, 12, 13)), 202612)

    def test_build_sample_clamps_floor_ratio(self):
        df = estimator.build_sample("中壢_青埔特區", 5, 30.0, floor_num=20, total_floors_num=14, parking_count=0)
        self.assertEqual(df.at[0, "floor_ratio"], 1.0)
        self.assertEqual(df.at[0, "has_parking"], 0)
        self.assertEqual(df.at[0, "building_type"], estimator.BUILDING_TYPE_HIGH_RISE)

    def test_judge_asking_price_tiers(self):
        self.assertEqual(estimator.judge_asking_price(900, 1000).icon, "🔥")
        self.assertEqual(estimator.judge_asking_price(1020, 1000).icon, "✅")
        self.assertEqual(estimator.judge_asking_price(1100, 1000).icon, "⚠️")
        self.assertEqual(estimator.judge_asking_price(1250, 1000).icon, "🚨")
        with self.assertRaises(ValueError):
            estimator.judge_asking_price(1000, 0)

    def test_find_similar_comps(self):
        comps = pd.DataFrame([
            {"living_zone": "A區", "tx_ym": 202608, "house_age": 10.0, "net_house_ping": 30.0},
            {"living_zone": "A區", "tx_ym": 202607, "house_age": 11.0, "net_house_ping": 31.0},
            {"living_zone": "A區", "tx_ym": 202606, "house_age": 35.0, "net_house_ping": 60.0},
            {"living_zone": "B區", "tx_ym": 202608, "house_age": 10.0, "net_house_ping": 30.0},
        ])
        res = estimator.find_similar_comps(comps, "A區", house_age=10.0, net_house_ping=30.0, top_k=2)
        self.assertEqual(len(res), 2)
        self.assertTrue((res["living_zone"] == "A區").all())
        self.assertEqual(res.iloc[0]["house_age"], 10.0)


@unittest.skipUnless(MODEL_PATH.exists(), "taoyuan_rf_model.joblib not found")
class TestModelIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(MODEL_PATH)

    def test_estimate_and_explain(self):
        sample = estimator.build_sample(
            "中壢_青埔特區", house_age=5, net_house_ping=32.0,
            floor_num=10, total_floors_num=15, parking_count=1,
            tx_ym=estimator.resolve_tx_ym(self.bundle),
        )
        est = estimator.estimate(self.bundle, sample, parking_count=1)
        self.assertGreater(est.pred_unit, 20.0)
        self.assertLess(est.low_unit, est.pred_unit)
        self.assertGreater(est.high_unit, est.pred_unit)
        self.assertAlmostEqual(est.est_total, est.pred_unit * 32.0 + est.park_total, places=4)

        factors = estimator.explain_price_factors(self.bundle["model"], sample)
        self.assertEqual(len(factors), 5)
        self.assertIn("單價影響 (萬/坪)", factors.columns)

    @unittest.skipUnless(COMPS_PATH.exists(), "recent_comps.csv not found")
    def test_real_comps_lookup(self):
        comps = pd.read_csv(COMPS_PATH)
        top5 = estimator.find_similar_comps(comps, "中壢_內壢生活圈", house_age=10.0, net_house_ping=30.0, top_k=5)
        self.assertEqual(len(top5), 5)


if __name__ == "__main__":
    unittest.main()
