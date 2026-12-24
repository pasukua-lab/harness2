import json
import tempfile
import unittest
from pathlib import Path

from harness2.distill import distill, redact


class DistillTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.runs = self.root / "runs"
        self.runs.mkdir()
        self.out = self.root / "out"
        self.policy = self.root / "policy.json"
        self.policy.write_text(json.dumps({
            "allowed_licenses": ["Apache-2.0"],
            "allowed_model_families": ["open-weights-approved"],
            "require_lineage_refs": True,
            "allowed_paths": ["src/**"],
            "denied_paths": ["**/.env"],
            "eval_paths": ["eval/**"]
        }))

    def tearDown(self):
        self.tmp.cleanup()

    def write_run(self, name="r1", **overrides):
        folder = self.runs / name
        folder.mkdir()
        record = {
            "task_id": "task-1", "run_id": name,
            "prompt": "Write a deterministic parser",
            "answer": "Use explicit parsing and tests.",
            "exit_code": 0, "tests": "passed", "lint": "passed",
            "diff": {"paths": ["src/parser.py"], "clean": True},
            "changed_paths": ["src/parser.py"],
            "lineage": {"license": "Apache-2.0", "model_family": "open-weights-approved",
                        "source_ref": "https://example/source"},
            "lineage_ref": "model-card#1",
            "verification_refs": ["ci://run/123"],
            "verification": {"refs": ["ci://run/123"]}
        }
        record.update(overrides)
        (folder / "run.json").write_text(json.dumps(record))
        return folder

    def test_verified_run_passes_and_manifest_counts(self):
        self.write_run()
        manifest = distill(self.runs, self.out, "sft", self.policy)
        self.assertEqual(manifest["counts"]["accepted"], 1)
        self.assertEqual(manifest["counts"]["quarantined"], 0)
        row = json.loads((self.out / "dataset.jsonl").read_text())
        self.assertEqual(row["review_status"], "verified")
        self.assertEqual(len(row["content_sha256"]), 64)

    def test_unverified_run_is_rejected(self):
        self.write_run(exit_code=1)
        manifest = distill(self.runs, self.out, "sft", self.policy)
        self.assertEqual(manifest["counts"]["accepted"], 0)
        q = json.loads((self.out / "quarantine.jsonl").read_text())
        self.assertIn("missing_or_nonzero_exit_code", q["reasons"])

    def test_license_mismatch_is_quarantined(self):
        self.write_run(lineage={"license": "CC-BY-NC-4.0", "model_family": "open-weights-approved",
                                "source_ref": "source"})
        manifest = distill(self.runs, self.out, "sft", self.policy)
        self.assertEqual(manifest["counts"]["quarantined"], 1)

    def test_secret_and_pii_are_redacted(self):
        clean, reasons = redact("token=ghp_abcdefghijklmnopqrstuvwxyz123456 user@example.com")
        self.assertIn("REDACTED_SECRET", clean)
        self.assertIn("REDACTED_PII", clean)
        self.assertIn("secret_detected", reasons)
        self.assertIn("pii_detected", reasons)

    def test_exact_duplicate_is_quarantined(self):
        self.write_run("r1")
        self.write_run("r2")
        manifest = distill(self.runs, self.out, "sft", self.policy)
        self.assertEqual(manifest["counts"]["accepted"], 1)
        self.assertEqual(manifest["counts"]["quarantined"], 1)

    def test_near_duplicate_is_quarantined(self):
        self.write_run("r1")
        self.write_run("r2", prompt="Write a deterministic parser.")
        manifest = distill(self.runs, self.out, "sft", self.policy)
        self.assertEqual(manifest["counts"]["accepted"], 1)
        self.assertEqual(manifest["counts"]["quarantined"], 1)

    def test_eval_overlap_is_quarantined(self):
        self.write_run(changed_paths=["eval/answers.json"])
        manifest = distill(self.runs, self.out, "sft", self.policy)
        self.assertEqual(manifest["counts"]["accepted"], 0)
        q = json.loads((self.out / "quarantine.jsonl").read_text())
        self.assertIn("eval_data_overlap", q["reasons"])


if __name__ == "__main__":
    unittest.main()
