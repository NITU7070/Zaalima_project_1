import tempfile
import unittest
from pathlib import Path

from src.config import CausalConfig
from src.dag import build_causal_dag, is_acyclic
from src.data_loader import load_market_data, split_pre_post
from src.dml import fit_dml
from src.reporting import generate_executive_report
from src.sensitivity import run_all_sensitivity_checks
from src.synthetic_control import fit_synthetic_control


class TestCausalEngine(unittest.TestCase):
    def setUp(self):
        self.cfg = CausalConfig(periods=36, donors=6, treat_start=22, base_lift=12.0, seed=42)
        self.df = load_market_data(self.cfg)

    def test_data_loader_and_split(self):
        self.assertEqual(len(self.df), 36 * 7)
        pre_df, post_df = split_pre_post(self.df, self.cfg)
        self.assertTrue((pre_df["period"] < self.cfg.treat_start).all())
        self.assertTrue((post_df["period"] >= self.cfg.treat_start).all())

    def test_causal_dag_acyclic_and_backdoor(self):
        dag = build_causal_dag(self.df, self.cfg)
        self.assertTrue(dag.is_acyclic)
        self.assertTrue(is_acyclic(dag.edges))
        self.assertIn("competitor_price", dag.backdoor_set)
        self.assertIn("demand", dag.backdoor_set)
        self.assertIn("digraph CausalPricingDAG", dag.dot_graph)

    def test_synthetic_control_weights_and_lift(self):
        sc = fit_synthetic_control(self.df, self.cfg)
        self.assertAlmostEqual(float(sc.weights.sum()), 1.0, places=5)
        self.assertTrue((sc.weights >= 0.0).all())
        self.assertGreater(sc.att, 5.0)
        self.assertGreater(sc.mspe_ratio, 2.0)

    def test_dml_ate_and_cate(self):
        dml = fit_dml(self.df, self.cfg, learner_name="ridge")
        self.assertGreater(dml.ate, 5.0)
        self.assertLess(dml.p_value, 0.05)
        self.assertFalse(dml.cate_by_segment.empty)

    def test_sensitivity_and_reporting(self):
        sc = fit_synthetic_control(self.df, self.cfg)
        dml = fit_dml(self.df, self.cfg, learner_name="ridge")
        sens = run_all_sensitivity_checks(self.df, sc, dml, self.cfg)
        self.assertGreater(sens.robustness_value, 0.0)
        self.assertLessEqual(sens.placebo_p_value, 1.0)
        self.assertFalse(sens.leave_one_out_df.empty)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "report.md"
            md = generate_executive_report(self.cfg, build_causal_dag(self.df, self.cfg), sc, dml, sens, out_path)
            self.assertTrue(out_path.exists())
            self.assertIn("Executive Causal Analysis Report", md)


if __name__ == "__main__":
    unittest.main()
