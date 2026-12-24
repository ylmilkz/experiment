import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agents.background import prepare_background_source
from agents.context_budget import generate_with_body_budget
from dataprocessing.input_quality import image_issue
from dataprocessing.restore_gossipcop_profiles import merge_profile


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(tokens)


class Processor:
    tokenizer = Tokenizer()


class LimitedModel:
    processor = Processor()

    def __init__(self):
        self.calls = 0

    def generate(self, images, prompt, max_tokens, system_prompt=None):
        self.calls += 1
        if len(prompt.split()) > 700:
            raise RuntimeError("CUDA out of memory")
        if not prompt.endswith("PRESERVE_MENU_AND_ROLE"):
            raise AssertionError("Instructions were truncated")
        return "Neutral context."


class InputPolicyTests(unittest.TestCase):
    def test_full_body_is_preserved_before_a_memory_limit(self):
        body = " ".join("word" + str(i) for i in range(2000))
        source = prepare_background_source({"title": "Headline", "body": body}, Tokenizer(), None)
        self.assertEqual(source["body"], body)
        self.assertFalse(source["truncated"])

    def test_memory_retry_preserves_instructions_and_records_truncation(self):
        body = " ".join("word" + str(i) for i in range(2000))
        model = LimitedModel()
        text, retained = generate_with_body_budget(model, [], body + "\nPRESERVE_MENU_AND_ROLE", 100, body)
        self.assertEqual(text, "Neutral context.")
        self.assertEqual(model.calls, 3)
        self.assertEqual(len(retained.split()), 500)
        self.assertTrue(model.last_body_context["truncated"])

    def test_interface_filter_does_not_reject_article_logos_by_filename(self):
        self.assertEqual(image_issue({"url": "https://web-static.archive.org/_static/images/toolbar/logo.png"}), "archive_interface")
        self.assertIsNone(image_issue({"url": "https://publisher.example/company-logo-at-event.jpg"}))

    def test_known_profile_values_are_preserved(self):
        old = {"followers_count": 42, "verified": False, "missing_fields": ["verified"]}
        restored, fields = merge_profile(old, {"followers_count": 999, "verified": True})
        self.assertEqual(restored["followers_count"], 42)
        self.assertTrue(restored["verified"])
        self.assertEqual(old["verified"], False)


if __name__ == "__main__":
    unittest.main()
