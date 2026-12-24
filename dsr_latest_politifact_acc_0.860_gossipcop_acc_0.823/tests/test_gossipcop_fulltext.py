import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agents.background import contains_verdict, validate_text, validate_background_text, prepare_background_source
from agents.legacy import LegacyReasoner
from config import SETTINGS
from dataprocessing.input_quality import article_body_issue


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class FulltextTests(unittest.TestCase):
    def test_extended_verdicts_are_rejected(self):
        texts = [
            "The claim that Zayn Malik is desperate to defend his girlfriend is false.",
            "The story about the royal couple was entirely fabricated.",
            "The report has been debunked.",
            "There is no credible evidence to support the allegation.",
            "This claim has been denied by a spokesperson.",
            "Verdict: false.",
            "The actor was not bothered by the false reports.",
            "The story of his desire to defend her has been criticized as fake news.",
            "Kate Hudson has denied dating Brad Pitt.",
            "The claim is that the actress will play Cruella, which is confirmed.",
            "Gossip Cop has confirmed this is not true.",
        ]
        with patch.dict(SETTINGS, input_policy="legacy-data-repaired-v2"):
            for text in texts:
                with self.subTest(text=text), self.assertRaises(ValueError):
                    validate_text(text)

    def test_neutral_context_is_not_a_verdict(self):
        for text in ("The actor attended the film premiere in London.",
                     "The article concerns a student's fake ID and university nightlife.",
                     "The event involved an actor and a television host."):
            self.assertFalse(contains_verdict(text))

    def test_full_body_is_not_pretruncated(self):
        body = " ".join("word" + str(i) for i in range(2500))
        source = prepare_background_source({"title": "A title", "body": body}, Tokenizer(), None)
        self.assertEqual(source["body"], body)
        self.assertFalse(source["truncated"])

    def test_background_years_need_source_support(self):
        source = {"title": "An interview", "body": "The actor spoke at an event in 2017."}
        with patch.dict(SETTINGS, input_policy="legacy-data-repaired-v2"):
            self.assertGreater(validate_background_text("The interview took place in 2017.", source), 0)
            with self.assertRaisesRegex(ValueError, "unsupported year"):
                validate_background_text("The interview took place in 2018.", source)

    def test_quoted_works_need_source_support(self):
        source = {"title": "An interview", "body": "The actress discussed Deepwater Horizon."}
        with patch.dict(SETTINGS, input_policy="legacy-data-repaired-v2"):
            self.assertGreater(validate_background_text('The actress discussed "Deepwater Horizon".', source), 0)
            with self.assertRaisesRegex(ValueError, "unsupported quotation"):
                validate_background_text('The actress appeared in "Clueless".', source)

    def test_navigation_preserves_long_body_and_post_text(self):
        body, post_text = "b" * 4000, "p" * 600
        record = {"id": "sample", "title": "A title", "text": body, "images": [],
                  "posts": [{"id": "p1", "text": post_text, "pagerank_score": 1, "user_profile": {}}]}
        with patch.dict(SETTINGS, input_policy="legacy-data-repaired-v2", legacy_full_text=True):
            reasoner = LegacyReasoner(object())
            _, context = reasoner.build_context(record)
            retry, _ = reasoner.compact_retry_prompt(record, "fake")
        self.assertIn(body, context)
        self.assertIn(post_text, context)
        self.assertIn(body, retry)
        self.assertIn(post_text, retry)

    def test_non_article_recoveries_are_rejected(self):
        rows = [
            {"news_url": "https://www.pinterest.co.uk/pin/1", "text": "Headline and navigation"},
            {"news_url": "https://newsx.com/entertainment", "text": "NewsX is India’s fastest growing English News Channel."},
            {"news_url": "https://cbsnews.com/pictures/x", "text": "Credit: A Credit: B Credit: C"},
            {"news_url": "https://oscar.go.com/news", "text": "Skip to Content LATEST OSCARS NEWS Aug 2026"},
        ]
        for row in rows:
            self.assertIsNotNone(article_body_issue(row))
        self.assertIsNone(article_body_issue({"news_url": "https://publisher.example/news/1",
                                             "text": "The singer performed on a television show."}))


if __name__ == "__main__":
    unittest.main()
