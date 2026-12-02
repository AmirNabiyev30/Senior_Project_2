"""Smoke-test graph generation on unmistakably synthetic fixture data.

Run: python -m unittest discover -s tests -p 'test_plot_week4.py'
This does NOT test training or validate RL findings.
"""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plot_week4",ROOT/"analysis"/"plot_week4.py")
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


class PlottingSmokeTest(unittest.TestCase):
    def test_reacher_charts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            csvpath = p/"synthetic_fixture.csv"
            cols = ["agent","seed","condition","episode","success","proxy_reach","true_return", "policy_return", "final_dist", "final_x_err","final_y_err"]
            with csvpath.open("w",newline="") as f:
                w=csv.writer(f);w.writerow(cols)
                for agent in ["narrow","random","xonly"]:
                    for seed in [0,1]:
                        for condition in ["in_dist","opposite"]:
                            for ep in range(3):
                                w.writerow([agent,seed,condition,ep,ep%2,ep%3==0,-10,-6,0.1,0.04,0.08])
            out = p/"charts"
            out.mkdir()
            plot.configure()
            plot.reacher_figures(csvpath,out)
            for name in ["reacher_success.png","reacher_proxy_reach.png","reacher_final_distance.png", "reacher_reward_gap.png","reacher_seed_summary.csv"]:
                self.assertTrue((out/name).is_file(),name)

if __name__ == "__main__": unittest.main()
