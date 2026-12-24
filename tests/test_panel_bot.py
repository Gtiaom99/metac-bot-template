"""Offline tests of the paid panel bot with scripted models and searches (no network, no spending)."""

import asyncio
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OPENROUTER_API_KEY", "test-not-used")

import litellm  # noqa: E402
from forecasting_tools import BinaryQuestion, GeneralLlm, MonetaryCostManager, NumericQuestion  # noqa: E402

import panel_bot as pb  # noqa: E402


class FakeLlm(GeneralLlm):
    def __init__(self, name, reply, pause=0.0):
        super().__init__(model=name)
        self.reply, self.pause, self.prompts = reply, pause, []

    async def invoke(self, prompt):  # type: ignore[override]
        self.prompts.append(prompt)
        await asyncio.sleep(self.pause)
        reply = self.reply(prompt) if callable(self.reply) else self.reply
        if isinstance(reply, Exception):
            raise reply
        return reply


def helper_reply(prompt):
    if "You are the critic" in prompt:
        return "CRITIQUE-TEXT"
    return "SEARCH: how often did this happen\n- **SEARCH:** latest official value"


def make_bot(replies, helper=helper_reply):
    panel = [FakeLlm(f"m{i}", r, pause=0.02 * (len(replies) - i)) for i, r in enumerate(replies)]
    bot = pb.PanelBot(
        panel=panel, helper=FakeLlm("helper", helper), publish_reports_to_metaculus=False
    )
    bot.searches = []

    async def fake_search(queries):
        bot.searches.append(queries)
        return f"RESULTS-{len(bot.searches)}"

    bot._keenable = fake_search
    return bot, panel


def forecast(bot, question):
    return asyncio.run(bot.forecast_question(question))


BINARY = dict(question_text="Will X happen?", page_url="u", id_of_post=1)


class PanelBotTest(unittest.TestCase):
    def setUp(self):
        for key in ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET"):
            os.environ.pop(key, None)

    def test_full_flow_uses_every_model_then_critic(self):
        lead = lambda p: "Probability: 50%" if "CRITIQUE-TEXT" in p else "Probability: 20%"
        bot, panel = make_bot([lead, "Probability: 40%", "Probability: 60%"])
        report = forecast(bot, BinaryQuestion(**BINARY))
        self.assertAlmostEqual(report.prediction, 0.45)  # median of 20, 40, 60, 50
        self.assertEqual([len(m.prompts) for m in panel], [2, 1, 1])
        self.assertIn("RESULTS-2", panel[1].prompts[0])  # gap-fill results reach the panel
        self.assertNotIn("CRITIQUE-TEXT", panel[1].prompts[0])
        self.assertNotIn("350 words", panel[0].prompts[0])
        self.assertEqual(bot.searches[1], ["how often did this happen", "latest official value"])

    def test_probability_is_capped(self):
        bot, _ = make_bot(["Probability: 0%"] * 3)
        self.assertAlmostEqual(forecast(bot, BinaryQuestion(**BINARY)).prediction, 0.03)

    def test_one_failed_model_is_survivable(self):
        bot, _ = make_bot(["Probability: 30%", RuntimeError("down"), "Probability: 30%"])
        report = forecast(bot, BinaryQuestion(**BINARY))
        self.assertAlmostEqual(report.prediction, 0.30)
        self.assertTrue(report.errors)

    def test_failed_helper_keeps_the_panel(self):
        bot, _ = make_bot(["Probability: 30%"] * 3, helper=RuntimeError("down"))
        self.assertAlmostEqual(forecast(bot, BinaryQuestion(**BINARY)).prediction, 0.30)

    def test_all_models_failed_posts_nothing(self):
        bot, _ = make_bot([RuntimeError("down")] * 3)
        with self.assertRaises(Exception):
            forecast(bot, BinaryQuestion(**BINARY))

    def test_numeric(self):
        def reply(base):
            return "\n".join(f"Percentile {p}: {base + p / 10}" for p in (10, 20, 40, 60, 80, 90))

        bot, _ = make_bot([reply(10), reply(12), reply(14)])
        q = NumericQuestion(
            **BINARY, upper_bound=50, lower_bound=0, open_upper_bound=True, open_lower_bound=True
        )
        cdf = forecast(bot, q).prediction.cdf
        self.assertEqual(len(cdf), 201)
        self.assertTrue(all(a.percentile <= b.percentile for a, b in zip(cdf, cdf[1:])))

    def test_every_model_has_a_price(self):
        pb.register_prices()
        for model in pb.PANEL_MODELS + [pb.HELPER_MODEL]:
            cost = litellm.completion_cost(
                model=model, prompt="word " * 1000, completion="word " * 1000
            )
            self.assertGreater(cost, 0, model)

    def test_expensive_question_skips_the_critic_round(self):
        def expensive(_):
            MonetaryCostManager.increase_current_usage_in_parent_managers(0.15)
            return "Probability: 30%"

        bot, panel = make_bot([expensive] * 3)
        self.assertAlmostEqual(forecast(bot, BinaryQuestion(**BINARY)).prediction, 0.30)
        self.assertEqual([len(m.prompts) for m in panel], [1, 1, 1])

    def test_real_client_reports_a_cost(self):
        """Through litellm itself, with its built-in mock reply instead of a network call."""
        pb.register_prices()
        llm = GeneralLlm(model=pb.LEAD_MODEL, mock_response="ok", allowed_tries=1)

        async def cost_of_one_call():
            with MonetaryCostManager() as cost:
                await llm.invoke("hello")
                await asyncio.sleep(0.5)  # litellm reports the cost just after the reply
                return cost.current_usage

        self.assertGreater(asyncio.run(cost_of_one_call()), 0)


if __name__ == "__main__":
    unittest.main()
