"""Tests for answer_parsing. Fixtures are real forecaster outputs from test run
49852966789 (bot-testing-area, 2026-12-16, OpenRouter free router).

Run: uv run python -m unittest discover -s tests -v
"""

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import answer_parsing as ap  # noqa: E402

FIX = Path(__file__).parent / "fixtures"


def fx(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


class RealRunOutputs(unittest.TestCase):
    def test_binary_fixtures(self):
        self.assertAlmostEqual(ap.parse_binary(fx("binary_43327.txt")), 0.001)
        self.assertEqual(ap.parse_binary(fx("binary_43325_a.txt")), 0.0)
        self.assertAlmostEqual(ap.parse_binary(fx("binary_43325_b.txt")), 0.12)

    def test_numeric_fixtures(self):
        self.assertEqual(
            ap.parse_numeric_percentiles(fx("numeric_43322.txt")),
            [(0.1, 3.0), (0.2, 3.3), (0.4, 3.6), (0.6, 3.9), (0.8, 4.4), (0.9, 5.0)],
        )
        self.assertEqual(
            [v for _, v in ap.parse_numeric_percentiles(fx("numeric_43323_negative.txt"))],
            [-30.0, -27.0, -24.0, -21.0, -18.0, -15.0],
        )
        self.assertEqual(
            [v for _, v in ap.parse_numeric_percentiles(fx("numeric_43321.txt"))],
            [0, 2, 3, 5, 7, 9],
        )
        self.assertEqual(
            [v for _, v in ap.parse_numeric_percentiles(fx("numeric_46224_big.txt"))],
            [5500000, 6200000, 7000000, 8000000, 8800000, 9600000],
        )

    def test_date_fixture_with_tie(self):
        got = ap.parse_date_percentiles(fx("date_43324_ties.txt"))
        self.assertIsNotNone(got)
        self.assertEqual(got[0], (0.1, datetime(2027, 1, 29, tzinfo=timezone.utc)))
        self.assertEqual(got[-1], (0.9, datetime(2027, 5, 28, tzinfo=timezone.utc)))

    def test_truncated_outputs_return_none(self):
        # These two failed in the real run: the model never wrote its final answer.
        self.assertIsNone(ap.parse_numeric_percentiles(fx("numeric_45517_truncated.txt")))
        self.assertIsNone(
            ap.parse_multiple_choice(
                fx("mc_46223_truncated.txt"), ["Democratic Party", "Republican Party", "Other"]
            )
        )


class Synthetic(unittest.TestCase):
    def test_binary_variants(self):
        self.assertAlmostEqual(ap.parse_binary("blah\n**Probability:** 35%"), 0.35)
        self.assertAlmostEqual(ap.parse_binary("Probability: 0.2"), 0.2)
        self.assertAlmostEqual(ap.parse_binary("Probability: 10%\n...\nProbability: 15%"), 0.15)
        self.assertIsNone(ap.parse_binary("I think it is likely."))
        self.assertIsNone(ap.parse_binary("Probability: 140%"))

    def test_numeric_uses_last_block_and_suffixes(self):
        text = "\n".join(f"Percentile {p}: {p}" for p in ap.PERCENTILES)
        text += "\nRevised:\n" + "\n".join(
            f"Percentile {p}: {v}" for p, v in zip(ap.PERCENTILES, ["1.5k", "2k", "2,500", "3,000", "4k", "5k"])
        )
        self.assertEqual(
            [v for _, v in ap.parse_numeric_percentiles(text)],
            [1500, 2000, 2500, 3000, 4000, 5000],
        )

    def test_numeric_rejects_decreasing_and_incomplete(self):
        dec = "\n".join(f"Percentile {p}: {100 - p}" for p in ap.PERCENTILES)
        self.assertIsNone(ap.parse_numeric_percentiles(dec))
        part = "\n".join(f"Percentile {p}: {p}" for p in ap.PERCENTILES[:5])
        self.assertIsNone(ap.parse_numeric_percentiles(part))

    def test_date_with_time(self):
        text = "\n".join(f"Percentile {p}: 2027-0{i + 1}-01T12:00:00Z" for i, p in enumerate(ap.PERCENTILES))
        got = ap.parse_date_percentiles(text)
        self.assertEqual(got[0][1], datetime(2027, 1, 1, 12, tzinfo=timezone.utc))

    def test_multiple_choice(self):
        opts = ["Democratic Party", "Republican Party", "Other"]
        text = "analysis...\nDemocratic Party: 60%\nRepublican Party: 38%\nOther: 2%"
        got = ap.parse_multiple_choice(text, opts)
        self.assertAlmostEqual(got["Democratic Party"], 0.6)
        self.assertAlmostEqual(sum(got.values()), 1.0)
        # "Option_A:" prefixes, decimals, bullets, bold
        text2 = "- **Option Democratic Party:** 0.5\n- Republican Party: 0.45\n- Other: 0.05"
        got2 = ap.parse_multiple_choice(text2, opts)
        self.assertAlmostEqual(got2["Other"], 0.05)
        # missing option -> None
        self.assertIsNone(ap.parse_multiple_choice("Democratic Party: 60%\nOther: 40%", opts))
        # sums far from 100 -> None
        self.assertIsNone(ap.parse_multiple_choice("Democratic Party: 60%\nRepublican Party: 60%\nOther: 60%", opts))

    def test_multiple_choice_option_names_overlap(self):
        opts = ["Other", "Other party"]
        got = ap.parse_multiple_choice("Other party: 30%\nOther: 70%", opts)
        self.assertAlmostEqual(got["Other"], 0.7)
        self.assertAlmostEqual(got["Other party"], 0.3)

    def test_follow_up_prompt_keeps_tail(self):
        p = ap.follow_up_prompt("Q?", "x" * 10000 + "END", "Probability: ZZ%")
        self.assertIn("END", p)
        self.assertLess(len(p), 6500)


if __name__ == "__main__":
    unittest.main()
