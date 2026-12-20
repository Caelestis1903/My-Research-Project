"""Small CPU-only implementation checks for the budget inventory and callback."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    from . import inventory as inv
    from .domain_worker import DomainStop, inspect
except ImportError:
    import inventory as inv
    from domain_worker import DomainStop, inspect


def curve(aucs):
    return [dict(epoch=e,validation={"d2t0_auc":x,"d2t1_auc":x})
            for e,x in enumerate(aucs,1)]


class InventoryChecks(unittest.TestCase):
    def test_earliest_strict_peak_and_loss_tolerance(self):
        history=[dict(epoch=1,macro_auc=.6,macro_logloss=.4),
                 dict(epoch=2,macro_auc=.6,macro_logloss=.3999999999999),
                 dict(epoch=3,macro_auc=.61,macro_logloss=.39)]
        self.assertEqual(inv.best_epoch(history[:2])["epoch"],1)
        self.assertEqual(inv.best_epoch(history,"macro_logloss",tolerance=1e-12,minimize=True)["epoch"],3)
        self.assertEqual(inv.best_epoch(history[:2],"macro_logloss",tolerance=1e-12,minimize=True)["epoch"],1)
        self.assertEqual(inv.best_epoch(history,start=2)["epoch"],3)

    def test_policy_and_real_completion(self):
        self.assertTrue(inv.needs_extension("P",10,10,10))
        self.assertFalse(inv.needs_extension("P",9,10,10))
        self.assertFalse(inv.needs_extension("P",9,9,10))
        self.assertFalse(inv.needs_extension("V",50,50,50))
        self.assertFalse(inv.needs_extension("F",10,10,10))
        self.assertTrue(inv.needs_extension("P",75,75,75))
        self.assertTrue(inv.needs_extension("P",125,125,125))
        with self.assertRaises(ValueError):
            inv.consecutive([{"epoch":1},{"epoch":10}],10)

    def test_domain_patience_priority_and_cap_return(self):
        aucs=[.51,.53]+[.53]*10
        decision=inspect(curve(aucs),2,12)
        self.assertEqual((decision["b"],decision["H"],decision["r"],decision["branch"]),(2,12,2,"patience"))
        decision=inspect(curve(aucs[:8]),2,8)
        self.assertEqual((decision["b"],decision["H"],decision["r"],decision["branch"]),(2,8,8,"cap"))
        decision=inspect(curve(aucs[:8]),2,100)
        self.assertEqual(decision["status"],"censored")
        decision=inspect(curve([.2+i*.001 for i in range(100)]),2,100)
        self.assertEqual((decision["b"],decision["H"],decision["r"]),(100,100,100))
        self.assertTrue(inv.needs_extension("P",decision["b"],decision["H"],100))
        stop=DomainStop(100)
        with self.assertRaises(ValueError):
            stop.update(2,.5)

    def test_freeze_stream_never_parses_later_records(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"events.jsonl"
            records=[dict(event="start"),dict(event="configuration_frozen",configuration_sha256="synthetic")]
            path.write_text("".join(json.dumps(x)+"\n" for x in records)+"forbidden sentinel\n")
            got,prefix=inv.validation_prefix(path,freeze_hash="synthetic")
            self.assertEqual(got,records)
            self.assertEqual(len(prefix),64)
            path.write_text('{"event":"fit_complete"}\n{"event":"test_start"}\nunparseable remainder\n')
            got,_=inv.validation_prefix(path)
            self.assertEqual(got,[dict(event="fit_complete")])
            with self.assertRaises(ValueError):
                inv.validation_prefix(path,freeze_hash="missing")

    def test_gaussian_alias_and_full_curve_comparison(self):
        raw=dict(dataset="movielens",arm="Gaussian",seed="2022",estimator="",model_kind="fixed_ema")
        self.assertEqual(inv.historical_curve_key(raw),("movielens","GAUSSIAN_A1",2022,"fixed_ema"))
        with self.assertRaises(ValueError):
            inv.historical_curve_key(raw | dict(estimator="online"))
        original=[dict(epoch=e,macro_auc=.6,macro_logloss=.4) for e in range(1,51)]
        aggregate=[dict(row) for row in original]
        aggregate[10]["macro_logloss"] += 1e-16
        self.assertEqual(inv.compare_curves(aggregate,original),original)
        aggregate[10]["macro_logloss"] += .01
        with self.assertRaises(ValueError):
            inv.compare_curves(aggregate,original)

    def test_r10_ordered_same_epoch_components(self):
        curves={"ema_fast":[dict(model_hash="f1"),dict(model_hash="f2")],
                "ema_slow":[dict(model_hash="s1"),dict(model_hash="s2")],
                "mh_logit":[dict(model_hash=inv.digest(["f1","s1"])),dict(model_hash=inv.digest(["f2","s2"]))]}
        selected=dict(component_roles=["ema_fast","ema_slow"],component_hashes=["f2","s2"],
                      selected_model_hash=inv.digest(["f2","s2"]))
        inv.verify_components(curves,"mh_logit",2,selected)
        for changed in (dict(component_roles=["ema_slow","ema_fast"]),
                        dict(component_hashes=["s2","f2"]),dict(component_hashes=["f1","s2"]),
                        dict(selected_model_hash=inv.digest(["s2","f2"]))):
            with self.assertRaises(ValueError):
                inv.verify_components(curves,"mh_logit",2,selected | changed)
        inv.verify_components(curves,"ema_fast",2,dict(component_roles=["ema_fast"],
                             component_hashes=["f2"],selected_model_hash="f2"))

    def test_syntax(self):
        for file in ("inventory.py","domain_worker.py","check_inventory.py"):
            ast.parse((Path(__file__).parent/file).read_text())


if __name__=="__main__":
    unittest.main(verbosity=2)
