"""All numbers and tokens are fabricated. No records, score sheets or student text."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from openessayscore.comparison import (ComparisonError, PREDICTIONS, REGISTRY,
                                       compare, demo, markdown)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.paths = [Path(directory.name) / f"private-file-{n}.csv" for n in range(3)]
        self.registry = [REGISTRY, ["fit", "trainuser", "training", "train", "", ""],
                         ["cal", "caluser", "calibration", "calibration", "", ""]]
        self.base, self.new = [PREDICTIONS], [PREDICTIONS]
        for n in range(10):
            row = f"private{n}"
            self.registry.append([row, f"author{n}", f"prompt{n%2}", "evaluation", 3, 3 + n%2])
            self.base.append([row, 6 + n%2])
            self.new.append([row, 6.5 if n%2 == 0 else 7])

    def save(self):
        for path, rows in zip(self.paths, (self.registry, self.base, self.new)):
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                csv.writer(stream).writerows(rows)
        return self.paths

    def evaluate(self):
        return compare(*self.save())

    def cli(self, *options):
        r, b, c = self.save()
        return subprocess.run([sys.executable, "-m", "openessayscore", "compare",
                               "--registry", r, "--baseline", b, "--candidate", c, *options],
                              capture_output=True, text=True, timeout=40)

    def test_cli_shuffled_exact_intersection_and_tie_to_even(self):
        self.new[1:] = reversed(self.new[1:])
        process = self.cli()
        self.assertEqual(process.returncode, 0)
        result = json.loads(process.stdout)
        self.assertEqual(result["candidate"]["qwk"], 1)
        self.assertEqual(result["candidate"]["mae"], .25)
        self.assertEqual(result["rater_strata"]["agree"]["n"], 5)
        self.assertNotIn("private", process.stdout + process.stderr)

    def test_cli_failure_does_not_echo_private_inputs_or_paths(self):
        self.new[1][1] = "private-invalid"
        process = self.cli("--format", "markdown")
        self.assertEqual(process.returncode, 2)
        self.assertEqual(process.stdout, "")
        self.assertEqual(json.loads(process.stderr), {"error": {"code": "BAD_PREDICTION"}})

    def test_synthetic_workflow_reverses_rank(self):
        report = demo()
        self.assertEqual(report["candidate_minus_baseline_mae"], {"pooled": -.25, "equal_prompt": .5})
        self.assertEqual(report["candidate"]["errors_ge_2"], 10)
        self.assertIn("RANK_REVERSAL_BY_PROMPT_WEIGHTING", report["warnings"])
        self.assertIn("Not accuracy evidence", markdown(report))

    def test_author_prompt_and_row_overlap_across_folds(self):
        for idx, value, code in [(1, "author0", "AUTHOR_OVERLAP"),
                                 (2, "prompt0", "PROMPT_OVERLAP"),
                                 (0, "private0", "DUPLICATE_ROW")]:
            with self.subTest(idx=idx):
                original = self.registry[2][idx]
                self.registry[2][idx] = value
                with self.assertRaisesRegex(ComparisonError, code):
                    self.evaluate()
                self.registry[2][idx] = original

    def test_no_silent_subset_or_duplicate(self):
        self.new.pop()
        with self.assertRaisesRegex(ComparisonError, "PREDICTION_KEY_MISMATCH"):
            self.evaluate()
        self.new.append(["extra", 1])
        with self.assertRaisesRegex(ComparisonError, "PREDICTION_KEY_MISMATCH"):
            self.evaluate()
        self.new.append(["extra", 2])
        with self.assertRaisesRegex(ComparisonError, "DUPLICATE_ROW"):
            self.evaluate()

    def test_untrusted_columns_and_rubric_are_rejected(self):
        self.registry[0] = (*REGISTRY, "essay_text")
        with self.assertRaisesRegex(ComparisonError, "BAD_HEADER"):
            self.evaluate()
        self.registry[0] = REGISTRY
        for score in ("", 7, "3.5", 20, -1):
            self.registry[-1][-1] = score
            with self.assertRaisesRegex(ComparisonError, "NEED_TWO_INTEGER"):
                self.evaluate()

    def test_prediction_bounds(self):
        for value in (-1, "NaN", "inf", 11, "1e999"):
            self.new[-1][-1] = value
            with self.assertRaisesRegex(ComparisonError, "BAD_PREDICTION"):
                self.evaluate()

    def test_constant_qwk_is_undefined_not_nan(self):
        for row in self.registry[3:]:
            row[-1] = 3
        for row in self.base[1:]:
            row[-1] = 6
        report = self.evaluate()
        self.assertIsNone(report["baseline"]["qwk"])
        self.assertIn("NO_DISPUTED_RATINGS", report["warnings"])
        json.dumps(report, allow_nan=False)

    def test_small_stratum_hides_complement_and_no_tokens_in_markdown(self):
        self.registry[-1][-1] = 3
        report = self.evaluate()
        self.assertIsNone(report["rater_strata"])
        self.assertNotIn("author0", markdown(report))
        self.assertNotIn("prompt0", markdown(report))
        for row in self.registry[3:]:
            row[1] = "single"
        with self.assertRaisesRegex(ComparisonError, "TOO_FEW_EVALUATION_AUTHORS"):
            self.evaluate()
