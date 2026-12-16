"""Offline tests for the two-query Keenable research merge (no network)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from integrations.keenable_searcher import KeenableSearcher  # noqa: E402


class FakeSearcher(KeenableSearcher):
    def __init__(self, by_query):
        super().__init__(api_key="")
        self.by_query = by_query
        self.calls = []

    def _search(self, query):
        self.calls.append(query)
        r = self.by_query[query]
        if isinstance(r, Exception):
            raise r
        return r


def item(url, desc="d", title=None):
    return {"url": url, "title": title or url, "description": desc}


class Merge(unittest.TestCase):
    def test_dedupe_skip_metaculus_and_trim(self):
        s = FakeSearcher({
            "q1": [item("https://a.com/x"), item("https://www.metaculus.com/questions/1/"),
                   item("https://b.com/y", "z" * 2000)],
            "q2": [item("https://a.com/x/"), item("https://c.com/n")],
        })
        out = s.get_merged_results(["q1", "q2"], per_query=6, max_snippet_chars=100)
        self.assertEqual(s.calls, ["q1", "q2"])
        self.assertNotIn("metaculus.com", out)
        self.assertEqual(out.count("\n   https://a.com/x"), 1)
        self.assertIn("https://c.com/n", out)
        self.assertIn("z" * 100 + " ...", out)
        self.assertNotIn("z" * 101, out)
        self.assertTrue(out.startswith("1. "))
        self.assertIn("\n\n3. ", out)

    def test_per_query_cap(self):
        s = FakeSearcher({"q": [item(f"https://s{i}.com") for i in range(10)]})
        out = s.get_merged_results(["q"], per_query=4)
        self.assertEqual(out.count("\n   https://"), 4)

    def test_one_failed_query_keeps_the_other(self):
        s = FakeSearcher({"q1": TimeoutError(), "q2": [item("https://ok.com")]})
        out = s.get_merged_results(["q1", "q2"])
        self.assertIn("https://ok.com", out)
        self.assertIn("search failed", out)

    def test_nothing_found(self):
        s = FakeSearcher({"q": [item("https://metaculus.com/q/1")]})
        self.assertEqual(s.get_merged_results(["q", ""]), "No Keenable search results found.")
        self.assertEqual(s.calls, ["q"])


class Queries(unittest.TestCase):
    def test_two_queries(self):
        import os
        os.environ.setdefault("OPENROUTER_API_KEY", "test-not-used")
        import main
        q = SimpleNamespace(question_text="Will  the Fed cut rates\nin January 2027?")
        qs = main.FallTemplateBot2026._keenable_queries(q)
        self.assertEqual(qs[0], "Will the Fed cut rates in January 2027?")
        self.assertTrue(qs[1].startswith("the Fed cut rates in January 2027 latest news "))


if __name__ == "__main__":
    unittest.main()
