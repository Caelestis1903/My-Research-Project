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

    def test_syntax(self):
        for file in ("inventory.py","domain_worker.py","check_inventory.py"):
            ast.parse((Path(__file__).parent/file).read_text())


if __name__=="__main__":
    unittest.main(verbosity=2)
