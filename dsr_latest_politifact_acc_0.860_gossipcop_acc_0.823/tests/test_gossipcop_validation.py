import copy
import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from dataprocessing.build_representative_split import collect_attributes, joint_split, representative_split
from dataprocessing.repair_gossipcop_inputs import body_issue, recovered_image_issue
from dataprocessing.prepare_gossipcop_refresh import evidence_requires_refresh
from scripts.refresh_legacy import background_worklist, training_command
from dataprocessing.curate_gossipcop import ambiguous_ids, assign_targets, validate_splits


class GossipCopValidationTests(unittest.TestCase):
    def test_conflicting_labels_are_excluded_without_guessing_a_label(self):
        records = [{"id": "a", "label": "fake", "title": "One headline", "text": "One article", "news_url": "www.example.com/story/"},
                   {"id": "b", "label": "real", "title": "Updated headline", "text": "Updated article", "news_url": "https://example.com/story"},
                   {"id": "c", "label": "real", "title": "Other headline", "text": "Other article", "news_url": "https://example.com/other"}]
        self.assertEqual(ambiguous_ids(records), {"a", "b"})

    def test_dual_gpu_training_starts_a_fresh_run_with_requested_schedule(self):
        command = training_command(["--dataset", "gossipcop", "--evidence-format", "legacy"], 100, 25, 5, 2)
        self.assertIn("torch.distributed.run", command)
        self.assertEqual(command[command.index("--nproc-per-node") + 1], "2")
        self.assertEqual(command[command.index("--min-epochs") + 1], "25")
        self.assertEqual(command[command.index("--effective-batch-size") + 1], "80")
        self.assertNotIn("--resume", command)
        from train import get_args, training_settings
        index = next(i for i, argument in enumerate(command) if Path(argument).name == "train.py")
        settings = training_settings(get_args(command[index + 1:]))
        self.assertEqual((settings["epochs"], settings["min_epochs"], settings["patience"]), (100, 25, 5))

    def test_reduced_cohort_targets_keep_population_and_proportions(self):
        rows = [{"id": str(i), "label": "fake" if i < 31 else "real", "path": str(i)} for i in range(70)]
        original = {"splits": {"train": [{}] * 60, "val": [{}] * 20, "test": [{}] * 20}}
        result = assign_targets(rows, original, 3407)
        self.assertEqual(Counter(item["label"] for items in result["splits"].values() for item in items),
                         Counter(item["label"] for item in rows))
        self.assertEqual({split: len(items) for split, items in result["splits"].items()},
                         {"train": 42, "val": 14, "test": 14})

    def test_final_input_check_rejects_cross_split_post_reuse(self):
        records = [(split, {}, {"id": split, "label": "real", "title": split, "text": split,
                                "preprocessing": {"legacy_input_format": "legacy-v1"},
                                "posts": [{"id": "same-post"}]}) for split in ("train", "val")]
        with patch("dataprocessing.curate_gossipcop.quality_issues", return_value=[]):
            with self.assertRaisesRegex(ValueError, "shared post crosses splits"):
                validate_splits(records)

    def test_joint_split_keeps_groups_and_label_counts_across_all_three_sets(self):
        rows = [{"id": "n" + str(i), "label": "fake" if i % 2 else "real", "path": "n" + str(i) + ".json"}
                for i in range(80)]
        manifest = {"dataset": "gossipcop", "splits": {"train": rows[:40], "val": rows[40:60], "test": rows[60:]}}
        attributes = {row["id"]: {"posts": 4 if i >= 40 else 100, "image_source": "archive",
                                  "group": "shared" if i in (1, 21, 41, 61) else row["id"],
                                  "body_words": 200 if i % 3 else 800, "image_count": 1,
                                  "domain": "a.example" if i % 4 else "b.example"}
                      for i, row in enumerate(rows)}
        result = joint_split(manifest, attributes, 3407)
        self.assertEqual(result, joint_split(manifest, attributes, 3407))
        assignments = {item["id"]: split for split, items in result["splits"].items() for item in items}
        self.assertEqual(len(assignments), 80)
        self.assertEqual(len({assignments["n" + str(i)] for i in (1, 21, 41, 61)}), 1)
        for split, items in result["splits"].items():
            self.assertEqual(Counter(item["label"] for item in items),
                             Counter(item["label"] for item in manifest["splits"][split]))
        self.assertFalse(result["split_policy"]["selection_uses_predictions"])
        self.assertEqual(result["split_policy"]["test"], "new_grouped_holdout")

    def test_shared_post_and_exact_body_groups_include_test_only_when_requested(self):
        manifest = {"splits": {split: [{"id": sid, "path": sid + ".json"}]
                               for split, sid in (("train", "a"), ("val", "b"), ("test", "c"))}}
        body = " ".join("word" + str(i) for i in range(30))
        rows = {
            "a.json": {"text": body, "posts": [{"id": "p1"}], "images": []},
            "b.json": {"text": "Different article", "posts": [{"id": "p1"}, {"id": "p2"}], "images": []},
            "c.json": {"text": body, "posts": [{"id": "p3"}], "images": []}}
        with patch.object(Path, "read_text", lambda path: json.dumps(rows[path.name])):
            original = collect_attributes(manifest, Path("inputs"))
            revised = collect_attributes(manifest, Path("inputs"), include_test=True)
        self.assertNotIn("group", original["c"])
        self.assertEqual({revised[sid]["group"] for sid in ("a", "b", "c")}, {"a"})

    def test_refresh_worklist_keeps_original_split_membership(self):
        manifest = {"dataset": "gossipcop", "splits": {
            split: [{"id": split + str(i), "label": "real", "path": split + str(i) + ".json"} for i in range(2)]
            for split in ("train", "val", "test")}}
        available = {item["id"] for items in manifest["splits"].values() for item in items} - {"train1"}
        result = background_worklist(manifest, available)
        self.assertEqual(result["splits"]["train"], manifest["splits"]["train"][1:])
        for split, items in result["splits"].items():
            self.assertTrue(items)
            self.assertTrue(all(item in manifest["splits"][split] for item in items))

    def test_background_rejects_standalone_verdicts_but_keeps_general_context(self):
        from agents.background import validate_text
        from config import SETTINGS
        with patch.dict(SETTINGS, {"input_policy": "legacy-data-repaired-v1"}):
            for text in ("This is true.", "It is false.", "The claim has been confirmed.",
                         "The claim is based on an opinion and does not have any factual basis."):
                with self.assertRaises(ValueError):
                    validate_text(text)
            self.assertGreater(validate_text("False claims about celebrity relationships often circulate online."), 0)

    def test_stored_path_reuse_depends_on_content_not_new_ranking_scores(self):
        original = {"title": "A news title", "text": "An article", "images": [{"path": "a.jpg", "clip_score": 0}],
                    "evidence_subset": {"fake_agent_paths": [["n1", "a.jpg"]], "real_agent_paths": []}}
        corrected = copy.deepcopy(original)
        corrected["images"][0]["clip_score"] = 0.3
        self.assertFalse(evidence_requires_refresh(original, corrected))
        corrected["images"][0]["input_usable"] = False
        self.assertTrue(evidence_requires_refresh(original, corrected))
        corrected = copy.deepcopy(original)
        corrected["text"] = "The restored article"
        self.assertTrue(evidence_requires_refresh(original, corrected))

    def test_data_only_policy_reuses_unchanged_background_signature(self):
        from config import SETTINGS
        from utils import background_signature
        inp = {"id": "n1", "title": "An example", "body": "Source text", "images": []}
        with patch.dict(SETTINGS, {"input_policy": None}):
            original = background_signature(inp, "fixed-model")
        with patch.dict(SETTINGS, {"input_policy": "legacy-data-repaired-v1"}):
            self.assertEqual(original, background_signature(inp, "fixed-model"))
        with patch.dict(SETTINGS, {"input_policy": "legacy-repaired-v1"}):
            self.assertNotEqual(original, background_signature(inp, "fixed-model"))

    def test_stratification_preserves_population_labels_and_test(self):
        rows = [{"id": "n" + str(i), "label": "fake" if i % 2 else "real", "path": "n" + str(i) + ".json"}
                for i in range(100)]
        manifest = {"dataset": "gossipcop", "splits": {"train": rows[:60], "val": rows[60:90], "test": rows[90:]}}
        attributes = {row["id"]: {"posts": 2 if i >= 60 else 40, "image_source": "recovered" if i < 20 else "archive"}
                      for i, row in enumerate(rows)}
        original = copy.deepcopy(manifest)
        result = representative_split(manifest, attributes, 3407)
        self.assertEqual(manifest, original)
        self.assertEqual(result["splits"]["test"], manifest["splits"]["test"])
        for split in ("train", "val", "test"):
            self.assertEqual(Counter(x["label"] for x in result["splits"][split]),
                             Counter(x["label"] for x in manifest["splits"][split]))
        assigned = [x["id"] for rs in result["splits"].values() for x in rs]
        self.assertEqual(len(set(assigned)), 100)
        self.assertEqual(result, representative_split(manifest, attributes, 3407))
        self.assertTrue(any(attributes[x["id"]]["image_source"] == "recovered" for x in result["splits"]["val"]))
        self.assertTrue(any(attributes[x["id"]]["posts"] == 2 for x in result["splits"]["train"]))

    def test_error_phrase_inside_article_does_not_remove_body(self):
        self.assertIsNone(body_issue('The website showed "please enable javascript", according to the reporter.'))
        self.assertEqual(body_issue("Please enable JavaScript to continue."), "website_placeholder")

    def test_recovered_asset_rules_do_not_reject_matching_news(self):
        image = {"recovered_from_article_page": True, "url": "https://example.com/heavenly-creatures-pauline-parker-dies.jpg"}
        self.assertIsNone(recovered_image_issue(image, "Pauline Parker dies"))
        self.assertEqual(recovered_image_issue(image, "Brad Pitt's secret lover pregnant"), "unrelated_recovered_article")
        self.assertIsNone(recovered_image_issue({"url": image["url"]}, "Brad Pitt's secret lover pregnant"))


if __name__ == "__main__":
    unittest.main()
