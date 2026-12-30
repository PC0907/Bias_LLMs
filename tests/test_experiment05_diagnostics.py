import unittest

from study import experiment05 as exp
from study import experiment05_diagnostics as audit


class Experiment05Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, keys = exp.generate(510417)
        cls.rows = [dict(k, part=i//768, prefix=f"[{k['gold'][0]},",
                         switch=k["live"] and k["dr"]>0 and k["dn"]>0,
                         correct=k["live"] and k["aligned"] and not k["neutral"] and k["dn"]<0)
                    for i,k in enumerate(keys)]

    def test_quartets(self):
        blocks = audit.quartets(self.rows)
        self.assertEqual(len(blocks), 384)
        self.assertTrue(all(audit.interaction(q, "switch")==1 for q in blocks))
        with self.assertRaises(ValueError):
            audit.quartets(self.rows + [next(r for r in self.rows if r["live"])])
        with self.assertRaises(ValueError):
            audit.quartets([r for r in self.rows if r["dr"]>0])

    def test_paired_contrasts(self):
        pairs = audit.matched_words(reversed(self.rows))
        live = audit.split(pairs, live=True)
        self.assertEqual(len(live), 768)
        for group, factors, expected in (
                (live, (), .25), (live, ("earlier",), .5),
                (live, ("earlier","aligned"), 1), (pairs, ("live","earlier"), .5)):
            self.assertEqual(audit.word_effect(group, "correct", *factors),
                             dict(estimate=expected, interval95=[expected, expected]))
        with self.assertRaises(ValueError):
            audit.word_effect(audit.split(live, earlier=True), "correct", "earlier")
        with self.assertRaises(ValueError):
            audit.matched_words(self.rows[1:])
        with self.assertRaises(ValueError):
            audit.matched_words([dict(self.rows[0], prefix="[100,")] + self.rows[1:])

    def test_scoring_tolerance(self):
        a = dict(score=[True, 1, .2])
        self.assertLess(audit.difference(a, dict(score=[True, 1, .2+1e-16])), 1e-12)
        for incorrect in ([True, 1, .201], [1, 1, .2], [True, 1], [True, 1, float("nan")]):
            with self.assertRaises(ValueError):
                audit.difference(a, dict(score=incorrect))
