"""End-to-end test of the forecast methods with a scripted fake LLM (no network).

Checks: local parse needs 1 LLM call; a rambling answer triggers exactly one
"final answer only" follow-up; the result passes forecasting_tools validation.

Run: uv run python -m unittest discover -s tests -v
"""

import asyncio
import os
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OPENROUTER_API_KEY", "test-not-used")

from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    DateQuestion,
    GeneralLlm,
    MultipleChoiceQuestion,
    NumericQuestion,
)

import main  # noqa: E402

FIX = Path(__file__).parent / "fixtures"


class ScriptedLlm(GeneralLlm):
    def __init__(self, replies):
        super().__init__(model="openrouter/openrouter/free")
        self._replies = list(replies)
        self.prompts = []

    async def invoke(self, prompt):  # type: ignore[override]
        self.prompts.append(prompt)
        if not self._replies:
            raise AssertionError("unexpected extra LLM call")
        return self._replies.pop(0)


def make_bot(replies):
    llm = ScriptedLlm(replies)
    bot = main.FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=1,
        publish_reports_to_metaculus=False,
        llms={"default": llm, "summarizer": llm, "parser": llm, "researcher": "no_research"},
    )
    return bot, llm


def run(coro):
    return asyncio.run(coro)


class BotFlow(unittest.TestCase):
    def test_binary_one_call(self):
        bot, llm = make_bot([(FIX / "binary_43325_b.txt").read_text()])
        q = BinaryQuestion(question_text="Will X?", page_url="u")
        r = run(bot._run_forecast_on_binary(q, ""))
        self.assertAlmostEqual(r.prediction_value, 0.12)
        self.assertEqual(len(llm.prompts), 1)

    def test_binary_clamped(self):
        bot, _ = make_bot([(FIX / "binary_43325_a.txt").read_text()])  # "Probability: 0%"
        r = run(bot._run_forecast_on_binary(BinaryQuestion(question_text="Will X?"), ""))
        self.assertAlmostEqual(r.prediction_value, 0.01)

    def test_numeric_truncated_then_follow_up(self):
        follow = "\n".join(
            f"Percentile {p}: {v}" for p, v in zip([10, 20, 40, 60, 80, 90], [1, 2, 3, 4, 6, 8])
        )
        bot, llm = make_bot([(FIX / "numeric_45517_truncated.txt").read_text(), follow])
        q = NumericQuestion(
            question_text="How many?",
            upper_bound=50,
            lower_bound=0,
            open_upper_bound=True,
            open_lower_bound=False,
        )
        r = run(bot._run_forecast_on_numeric(q, ""))
        self.assertEqual(len(llm.prompts), 2)
        self.assertIn("ONLY the final answer", llm.prompts[1])
        self.assertEqual([p.value for p in r.prediction_value.declared_percentiles], [1, 2, 3, 4, 6, 8])
        self.assertIn("Final answer:", r.reasoning)
        self.assertEqual(len(r.prediction_value.cdf), 201)  # library builds a full valid CDF

    def test_numeric_out_of_range_asks_once_for_correction(self):
        # Real output from run 49937261877: a per-day average read as a total count.
        fixed = "\n".join(f"Percentile {p}: {v}" for p, v in zip([10, 20, 40, 60, 80, 90], [0.2, 0.25, 0.3, 0.35, 0.45, 0.55]))
        bot, llm = make_bot([(FIX / "numeric_45517_out_of_range.txt").read_text(), fixed])
        q = NumericQuestion(
            question_text="What will the average new forecasters per day be?",
            upper_bound=0.805,
            lower_bound=0.095,
            open_upper_bound=True,
            open_lower_bound=True,
        )
        r = run(bot._run_forecast_on_numeric(q, ""))
        self.assertEqual(len(llm.prompts), 2)
        self.assertIn("outside the range", llm.prompts[1])
        self.assertIn("0.095", llm.prompts[1])
        self.assertEqual([p.value for p in r.prediction_value.declared_percentiles], [0.2, 0.25, 0.3, 0.35, 0.45, 0.55])
        self.assertIn("Corrected final answer:", r.reasoning)

    def test_numeric_out_of_range_twice_still_fails(self):
        bot, llm = make_bot([(FIX / "numeric_45517_out_of_range.txt").read_text(), (FIX / "numeric_45517_out_of_range.txt").read_text()])
        q = NumericQuestion(question_text="x", upper_bound=0.805, lower_bound=0.095, open_upper_bound=True, open_lower_bound=True)
        with self.assertRaises(Exception):
            run(bot._run_forecast_on_numeric(q, ""))
        self.assertEqual(len(llm.prompts), 2)

    def test_numeric_real_big_values(self):
        bot, llm = make_bot([(FIX / "numeric_46224_big.txt").read_text()])
        q = NumericQuestion(
            question_text="Outlays?",
            upper_bound=12000000,
            lower_bound=3000000,
            open_upper_bound=True,
            open_lower_bound=True,
        )
        r = run(bot._run_forecast_on_numeric(q, ""))
        self.assertEqual(r.prediction_value.declared_percentiles[-1].value, 9600000)
        self.assertEqual(len(llm.prompts), 1)

    def test_date_with_tie(self):
        bot, llm = make_bot([(FIX / "date_43324_ties.txt").read_text()])
        q = DateQuestion(
            question_text="When?",
            upper_bound=datetime(2027, 5, 28, tzinfo=timezone.utc),
            lower_bound=datetime(2026, 12, 1, tzinfo=timezone.utc),
            open_upper_bound=True,
            open_lower_bound=False,
        )
        r = run(bot._run_forecast_on_date(q, ""))
        # p80 == p90 == upper bound: the library keeps them (as in the real run, which
        # posted fine) and must still build a valid, increasing CDF.
        cdf = [p.percentile for p in r.prediction_value.cdf]
        self.assertEqual(len(cdf), 201)
        self.assertTrue(all(b > a for a, b in zip(cdf, cdf[1:])))
        self.assertEqual(len(llm.prompts), 1)

    def test_mc_truncated_then_follow_up(self):
        opts = ["Democratic Party", "Republican Party", "Other"]
        follow = "Democratic Party: 62%\nRepublican Party: 36%\nOther: 2%"
        bot, llm = make_bot([(FIX / "mc_46223_truncated.txt").read_text(), follow])
        q = MultipleChoiceQuestion(question_text="Who wins?", options=opts)
        r = run(bot._run_forecast_on_multiple_choice(q, ""))
        self.assertEqual(len(llm.prompts), 2)
        got = {o.option_name: o.probability for o in r.prediction_value.predicted_options}
        self.assertAlmostEqual(got["Democratic Party"], 0.62)
        self.assertIn("Other: XX%", llm.prompts[1])

    def test_falls_back_to_llm_parser(self):
        # Follow-up still unparseable -> structure_output with the parser LLM (1 sample).
        bot, llm = make_bot(["no idea", "still no idea", '{"prediction_in_decimal": 0.3}'])
        r = run(bot._run_forecast_on_binary(BinaryQuestion(question_text="Will X?"), ""))
        self.assertAlmostEqual(r.prediction_value, 0.3)
        self.assertEqual(len(llm.prompts), 3)


if __name__ == "__main__":
    unittest.main()
