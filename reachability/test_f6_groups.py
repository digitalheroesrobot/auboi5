import unittest

from core.f6_groups import GROUP, current_method, run_method


class F6MethodContextTests(unittest.TestCase):
    def test_method_group_ids_are_scoped(self):
        for kind, group_id in GROUP.items():
            with self.subTest(kind=kind):
                metadata = run_method(kind, {7, 2}, lambda: current_method())
                self.assertEqual(metadata, {
                    "method": kind,
                    "group_id": group_id,
                    "patches": (2, 7),
                })
                self.assertIsNone(current_method())

    def test_context_is_reset_after_analyser_failure(self):
        def fail():
            raise RuntimeError("expected test failure")

        with self.assertRaisesRegex(RuntimeError, "expected test failure"):
            run_method("hole", {3}, fail)
        self.assertIsNone(current_method())


if __name__ == "__main__":
    unittest.main()
