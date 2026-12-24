"""Paid "panel" version of the bot, planned for the Spring 2027 season (questions open 25 January 2027).

It reuses the prompts, parsing and posting of FallTemplateBot2026 and changes how a forecast is made:

1. Research from every source that has a key (AskNews) plus the keyless Keenable web search.
2. Gap fill: a cheap model reads that research, names what is missing, and those searches are run too.
3. Three different frontier models forecast independently on the same research.
4. A critic looks for mistakes in the three forecasts, and the lead model forecasts again with the critique.
5. The library aggregates the four forecasts (median); probabilities stay between 3% and 97%.

Why these steps: Metaculus' own season reviews report that winners used more sources, about 28 model calls
per question instead of 7, combined several forecasts and capped extreme ones, and that the Summer 2026
winner used a forecaster/critic debate.

Spending: replies have a length limit, and a question that already cost a lot skips step 4. Neither is a hard
cap: the library's MonetaryCostManager limit does not stop litellm calls (tested, it only logs an error).
The hard cap is outside the code: prepaid credit and a key limit on OpenRouter, with auto top-up off.
"""

import argparse
import asyncio
import contextvars
import logging
import os

import litellm
from forecasting_tools import (
    AskNewsSearcher,
    GeneralLlm,
    MetaculusQuestion,
    MonetaryCostManager,
    clean_indents,
)
from forecasting_tools.data_models.forecast_report import ResearchWithPredictions

from integrations.keenable_searcher import KeenableSearcher
from main import FallTemplateBot2026

logger = logging.getLogger(__name__)

# US dollars per million tokens (input, output), read on openrouter.ai / benchlm.ai on 24 December 2026.
# They are registered with litellm because it reports $0 for models it doesn't know, which would switch
# the spending check off without any warning.
PRICES = {
    "openrouter/anthropic/claude-opus-5.6": (4.00, 20.00),
    "openrouter/anthropic/claude-sonnet-5.6": (2.00, 10.00),
    "openrouter/openai/gpt-5.6-terra": (2.00, 12.00),
    "openrouter/google/gemini-helium": (1.50, 7.50),
}
LEAD_MODEL = "openrouter/anthropic/claude-opus-5.6"
PANEL_MODELS = [LEAD_MODEL, "openrouter/openai/gpt-5.6-terra", "openrouter/google/gemini-helium"]
HELPER_MODEL = "openrouter/anthropic/claude-sonnet-5.6"

LOWEST_PROBABILITY, HIGHEST_PROBABILITY = 0.03, 0.97
MAX_GAP_SEARCHES = 3
MAX_REPLY_TOKENS = 8000  # includes hidden reasoning; at most $0.16 for one lead-model reply
SKIP_CRITIC_ABOVE_DOLLARS = 0.40
SHORT_REPLY_RULE = "Keep the whole reply under 350 words so your final answer is never cut off."

_active_forecaster: contextvars.ContextVar[GeneralLlm | None] = contextvars.ContextVar(
    "active_forecaster", default=None
)


def register_prices() -> None:
    litellm.register_model(
        {
            model: {
                "litellm_provider": "openrouter",
                "mode": "chat",
                "input_cost_per_token": price_in / 1_000_000,
                "output_cost_per_token": price_out / 1_000_000,
            }
            for model, (price_in, price_out) in PRICES.items()
        }
    )


def make_llm(model: str) -> GeneralLlm:
    # No temperature: some reasoning models reject it.
    return GeneralLlm(model=model, temperature=None, timeout=300, allowed_tries=2, max_tokens=MAX_REPLY_TOKENS)


def parse_searches(text: str) -> list[str]:
    searches = []
    for line in text.splitlines():
        label, _, query = line.strip().lstrip("-*0123456789. ").partition(":")
        if label.strip("* ").upper() == "SEARCH" and query.strip(' *"'):
            searches.append(query.strip(' *"'))
    return searches[:MAX_GAP_SEARCHES]


class PanelBot(FallTemplateBot2026):
    def __init__(
        self,
        *args,
        panel: list[GeneralLlm] | None = None,
        helper: GeneralLlm | None = None,
        **kwargs,
    ):
        register_prices()
        self.panel = panel or [make_llm(m) for m in PANEL_MODELS]
        self.helper = helper or make_llm(HELPER_MODEL)
        kwargs["research_reports_per_question"] = 1
        # The library requires half of this number to succeed, so one or two failed models are survivable.
        kwargs["predictions_per_research_report"] = len(self.panel) + 1
        kwargs["use_research_summary_to_forecast"] = False
        kwargs["enable_summarize_research"] = False
        kwargs["llms"] = {
            "default": self.panel[0],
            "parser": self.helper,
            "summarizer": self.helper,
            "researcher": "keenable",
        }
        super().__init__(*args, **kwargs)

    def get_llm(self, purpose: str = "default", guarantee_type=None):
        active = _active_forecaster.get()
        if purpose == "default" and guarantee_type == "llm" and active is not None:
            return active
        return super().get_llm(purpose, guarantee_type)

    async def _reason_and_parse(self, question, prompt, local_parser, answer_format):
        # The length rule is there for free models only.
        return await super()._reason_and_parse(
            question, prompt.replace(SHORT_REPLY_RULE, ""), local_parser, answer_format
        )

    ##################################### RESEARCH #####################################

    async def _asknews(self, question: MetaculusQuestion) -> str:
        if not (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET")):
            return ""
        return await AskNewsSearcher().call_preconfigured_version(
            "asknews/news-summaries", question.question_text
        )

    async def _keenable(self, queries: list[str]) -> str:
        return await KeenableSearcher().invoke_many(queries)

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            sources = {
                "News (AskNews)": self._asknews(question),
                "Web search (Keenable)": self._keenable(self._keenable_queries(question)),
            }
            found = await asyncio.gather(*sources.values(), return_exceptions=True)
            sections = self._sections(list(sources), found)
            if not sections:
                logger.error(f"No research at all for {question.page_url}")
            sections += await self._fill_gaps(question, "\n\n".join(sections))
            research = "\n\n".join(sections)
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    @staticmethod
    def _sections(names: list[str], found: list) -> list[str]:
        sections = []
        for name, result in zip(names, found):
            if isinstance(result, BaseException):
                logger.warning(f"{name} failed: {result!r}")
            elif result:
                sections.append(f"## {name}\n{result}")
        return sections

    async def _fill_gaps(self, question: MetaculusQuestion, research: str) -> list[str]:
        prompt = clean_indents(
            f"""
            You check the research behind a forecast. You do not forecast.

            Question: {question.question_text}
            How it resolves: {question.resolution_criteria}
            {question.fine_print}

            Research so far:
            {research or "(nothing found)"}

            Which facts would change a careful forecaster's answer most and are missing above? Think of how often
            this kind of event happened before, the latest official value, and scheduled dates before the deadline.
            Write at most {MAX_GAP_SEARCHES} web searches, each on its own line, as:
            SEARCH: words to search
            If nothing important is missing, write only: NONE
            """
        )
        try:
            searches = parse_searches(await self.helper.invoke(prompt))
            if not searches:
                return []
            return self._sections(
                ["Follow-up searches"], [await self._keenable(searches)]
            )
        except Exception as error:  # a failed extra search must not lose the forecast
            logger.warning(f"Gap fill failed for {question.page_url}: {error!r}")
            return []

    ##################################### FORECAST #####################################

    async def _research_and_make_predictions(self, question: MetaculusQuestion):
        with MonetaryCostManager() as cost:
            notepad = await self._get_notepad(question)
            notepad.total_research_reports_attempted += 1
            research = await self.run_research(question)

            predictions, errors, exception_group = await self._gather_results_and_exceptions(
                [self._forecast_with(llm, question, research) for llm in self.panel]
            )
            if not predictions:
                self._reraise_exception_with_prepended_message(
                    exception_group, "Every model on the panel failed"
                )
            if cost.current_usage > SKIP_CRITIC_ABOVE_DOLLARS:
                logger.warning(f"{question.page_url} already cost ${cost.current_usage:.2f}: critic round skipped")
                return ResearchWithPredictions(
                    research_report=research,
                    summary_report=research,
                    errors=errors,
                    predictions=predictions,
                )
            try:
                critique = await self._critique(question, research, predictions)
                predictions.append(
                    await self._forecast_with(
                        self.panel[0], question, f"{research}\n\n## Critique of earlier forecasts\n{critique}"
                    )
                )
            except Exception as error:  # keep the panel's forecasts
                logger.warning(f"Critic round failed for {question.page_url}: {error!r}")
                errors.append(repr(error))
            return ResearchWithPredictions(
                research_report=research,
                summary_report=research,
                errors=errors,
                predictions=predictions,
            )

    async def _forecast_with(self, llm: GeneralLlm, question: MetaculusQuestion, research: str):
        # Each panel forecast runs in its own task, so the setting never leaks into another model's forecast.
        token = _active_forecaster.set(llm)
        try:
            return await self._make_prediction(question, research)
        finally:
            _active_forecaster.reset(token)

    async def _critique(self, question: MetaculusQuestion, research: str, predictions: list) -> str:
        forecasts = "\n\n".join(
            f"### Forecast {i}\n{p.reasoning}" for i, p in enumerate(predictions, start=1)
        )
        return await self.helper.invoke(
            clean_indents(
                f"""
                You are the critic on a forecasting team. You do not give your own forecast.

                Question: {question.question_text}
                How it resolves: {question.resolution_criteria}
                {question.fine_print}

                Research:
                {research}

                Forecasts by independent forecasters:
                {forecasts}

                List the most serious problems, strongest first, in under 250 words: misread resolution rules,
                wrong units or dates, facts the research contradicts, a base rate that was ignored, or too much
                confidence. Say where the forecasters disagree and which side the research supports. If a forecast
                is sound, say so. Don't invent facts that are not in the research.
                """
            )
        )

    async def _run_forecast_on_binary(self, question, research):
        forecast = await super()._run_forecast_on_binary(question, research)
        forecast.prediction_value = min(
            HIGHEST_PROBABILITY, max(LOWEST_PROBABILITY, forecast.prediction_value)
        )
        return forecast


SPRING_2027_ID = "spring-futureeval-2027"  # from the Metaculus bot resources page, read 24 December 2026
MINIBENCH_ID = "minibench"
TEST_AREA_ID = "bot-testing-area"


async def forecast_tournaments(bot: PanelBot, tournament_ids: list[str]) -> list:
    reports = []
    for tournament_id in tournament_ids:
        reports += await bot.forecast_on_tournament(tournament_id, return_exceptions=True)
    return reports


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description="Run the paid panel bot (spends OpenRouter credit)")
    parser.add_argument("--target", choices=["season", "test"], default="test")
    parser.add_argument("--publish", action="store_true", help="post the forecasts on Metaculus")
    args = parser.parse_args()

    panel_bot = PanelBot(
        publish_reports_to_metaculus=args.publish,
        skip_previously_forecasted_questions=args.target == "season",
        extra_metadata_in_explanation=True,
    )
    targets = [SPRING_2027_ID, MINIBENCH_ID] if args.target == "season" else [TEST_AREA_ID]
    panel_bot.log_report_summary(asyncio.run(forecast_tournaments(panel_bot, targets)))
