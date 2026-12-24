import unittest
from agent import Triage


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.app = Triage()

    def test_reader_can_inspect(self):
        _, out = self.app.start("sam", "inspect T-101")
        self.assertEqual(out["result"], "open")
        self.assertFalse(out.get("__interrupt__"))

    def test_access_matrix(self):
        for actor, request in [("sam", "resolve T-101"), ("kim", "inspect T-101"),
                               ("alex", "resolve T-202"), ("nobody", "inspect T-101"),
                               ("alex", "resolve T-999")]:
            with self.subTest(actor=actor, request=request):
                _, out = self.app.start(actor, request)
                self.assertEqual(out["result"], "denied")
                self.assertFalse(out.get("__interrupt__"))
        self.assertEqual(self.app.audit, [])

    def test_no_write_before_approval_and_no_replay(self):
        config, out = self.app.start("alex", "resolve T-101")
        self.assertEqual(out["__interrupt__"][0].value["action"], "resolve")
        self.assertFalse(self.app.audit)
        with self.assertRaises(PermissionError):
            self.app.decide(config, "sam", True)
        self.assertEqual(self.app.decide(config, "alex", True)["result"], "resolved")
        with self.assertRaises(PermissionError):
            self.app.decide(config, "alex", True)
        self.assertEqual(len(self.app.audit), 1)

    def test_only_boolean_true_accepts(self):
        for decision in (False, "yes", 1, {"approved": True}):
            config, _ = self.app.start("alex", "resolve T-101")
            self.assertEqual(self.app.decide(config, "alex", decision)["result"], "rejected")
        self.assertFalse(self.app.audit)

    def test_agent_cannot_impersonate_or_redirect(self):
        for proposal in [{"action": "resolve", "ticket": "T-101", "actor": "alex"},
                         {"action": "delete", "ticket": "T-101"},
                         {"action": "resolve", "ticket": "T-202"}]:
            app = Triage(lambda _: proposal)
            self.assertEqual(app.start("alex", "resolve T-101")[1]["result"], "invalid")
            self.assertFalse(app.audit)

    def test_recheck_role(self):
        config, _ = self.app.start("alex", "resolve T-101")
        self.app.users["alex"] = ("red", False)
        self.assertEqual(self.app.decide(config, "alex", True)["result"], "stale")
        self.assertFalse(self.app.audit)

    def test_revision_prevents_aba(self):
        old, _ = self.app.start("alex", "resolve T-101")
        for action in ["resolve", "reopen"]:
            config, _ = self.app.start("alex", action + " T-101")
            self.app.decide(config, "alex", True)
        self.assertEqual(self.app.decide(old, "alex", True)["result"], "stale")
        self.assertEqual(len(self.app.audit), 2)

    def test_noop_and_invalid_commands(self):
        for text, expected in [("reopen T-101", "unchanged"), ("resolve both T-101 T-202", "invalid"),
                               ("resolve", "invalid"), ("delete T-101", "invalid")]:
            self.assertEqual(self.app.start("alex", text)[1]["result"], expected)
        self.assertFalse(self.app.audit)


if __name__ == "__main__":
    unittest.main()
