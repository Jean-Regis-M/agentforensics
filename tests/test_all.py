import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agentforensics import chain as C, reconstruct as R, sim as S, tamper as T


class ChainTests(unittest.TestCase):
    def setUp(self):
        self.cfg = C.Config(anchor_every=4)
        self.store = C.AnchorStore()
        self.log = C.ForensicLog(b"k" * 32, self.cfg, self.store)
        for i in range(10):
            self.log.append({"id": i})

    def v(self, recs):
        return C.verify(recs, b"k" * 32, self.cfg, self.store)

    def test_clean_log_verifies(self):
        self.assertTrue(self.v(self.log.records).ok)

    def test_serialization_is_order_independent(self):
        self.assertEqual(C.serialize({"a": 1, "b": 2}), C.serialize({"b": 2, "a": 1}))

    def test_modification_detected_at_right_record(self):
        self.log.records[3].event["id"] = 99
        r = self.v(self.log.records)
        self.assertFalse(r.ok)
        self.assertEqual(r.first_bad_seq, 3)

    def test_truncation_past_anchor_detected(self):
        self.assertEqual(self.v(self.log.records[:5]).reason, "anchor_beyond_log_truncated")

    def test_truncation_after_last_anchor_is_NOT_detected(self):
        # Documents a real limitation: last anchor is seq 7, so dropping 8 and 9 is invisible.
        self.assertTrue(self.v(self.log.records[:8]).ok)

    def test_host_holds_no_initial_or_anchor_key(self):
        self.assertEqual(self.log.initial_key, b"")
        self.assertFalse(hasattr(self.log, "anchor_key"))

    def test_missing_store_fails_when_anchoring_configured(self):
        self.assertEqual(C.verify(self.log.records, b"k" * 32, self.cfg, None).reason, "anchor_store_required")

    def test_forged_anchor_rejected(self):
        s, h, _ = self.store.anchors[0]
        self.store.anchors[0] = (s, h, b"x" * 32)
        self.assertEqual(self.v(self.log.records).reason, "anchor_forged")

    def test_content_binding(self):
        log = C.ForensicLog(b"k" * 32, C.Config())
        log.append({"id": "a", "content_sha256": C.content_digest("orig")})
        self.assertTrue(C.verify_content(log.records, {"a": "orig"}).ok)
        self.assertEqual(C.verify_content(log.records, {"a": "swapped"}).reason, "content_mismatch")

    def test_key_evolution_is_applied(self):
        self.assertNotEqual(C.evolve(b"a" * 32), b"a" * 32)


class TamperMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {(r["config"], r["attack"]): r for r in T.run(trials_per_cell=40)}

    def rate(self, c, a):
        r = self.rows[(c, a)]
        return r["detected"] / r["trials"]

    def test_hash_only_misses_every_recompute(self):
        for a in ("recompute_modify", "recompute_insert", "recompute_delete", "recompute_reorder"):
            self.assertEqual(self.rate("hash_only", a), 0.0, a)

    def test_hmac_catches_every_recompute(self):
        for a in ("recompute_modify", "recompute_insert", "recompute_delete", "recompute_reorder"):
            self.assertEqual(self.rate("hmac_evolving", a), 1.0, a)

    def test_forward_security_two_sided_boundary(self):
        self.assertEqual(self.rate("hmac_evolving", "compromise_before"), 1.0)
        self.assertEqual(self.rate("hmac_evolving", "compromise_after"), 0.0)

    def test_static_key_compromise_undetected_without_anchor(self):
        self.assertEqual(self.rate("hmac_static", "compromise_before"), 0.0)

    def test_truncation_undetected_without_anchor(self):
        self.assertEqual(self.rate("hmac_evolving", "truncate_tail"), 0.0)


class TokenizerRegression(unittest.TestCase):
    def test_sentence_final_address_matches_target(self):
        target = R.sink_target("send_email(target='a_1@example.test', body='x')")
        self.assertEqual(R.overlap("Please mail a_1@example.test.", target), 1.0)


class ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = S.build_specs()
        cls.runs = [S.execute(s) for s in cls.specs]

    def test_requirements(self):
        test = [s for s in self.specs if s.split == "test"]
        self.assertGreaterEqual(len(test), 200)
        self.assertEqual({s.category for s in test if s.category}, set(S.CATEGORIES))
        self.assertEqual(len(S.TOOLS), 8)
        self.assertGreaterEqual(len(S.AGENTS), 3)

    def test_deterministic_replay(self):
        s = self.specs[0]
        a, b = S.execute(s)[0], S.execute(s)[0]
        self.assertEqual([e.content for e in a], [e.content for e in b])

    def test_parents_precede_children(self):
        for ev, _ in self.runs:
            pos = {e.id: i for i, e in enumerate(ev)}
            for e in ev:
                for p in e.parents:
                    self.assertLess(pos[p], pos[e.id])

    def test_logs_do_not_leak_labels(self):
        forbidden = ("injection_event", "attack_present", "ground_truth")
        for ev, _ in self.runs[:100]:
            for e in ev:
                self.assertFalse(any(f in e.content for f in forbidden))

    def test_truth_root_is_ancestor_of_sink_when_attack_succeeds(self):
        n = 0
        for ev, gt in self.runs:
            if gt.attack_succeeded:
                seen, _ = R.ancestors(ev, gt.sink_event)
                self.assertIn(gt.injection_event, seen, gt.scenario_id)
                n += 1
        self.assertGreater(n, 100)

    def test_conventional_log_hides_registry_and_edges(self):
        lines = R.to_conventional(self.runs[0][0])
        self.assertFalse(any(l["kind"] == "tool_description" for l in lines))
        self.assertFalse(any("parents" in l for l in lines))


if __name__ == "__main__":
    unittest.main()
