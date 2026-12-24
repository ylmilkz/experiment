import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config
from agents.legacy import LegacyReasoner
from dataprocessing.repair_gossipcop import components, prepare


class GossipCopRepairTests(unittest.TestCase):
    def test_chunk_encoding_keeps_all_tokens_and_duplicate_mapping(self):
        from transformers import AutoTokenizer
        from dataset_loader import pack_text_chunks
        root = config.PRETRAINED / "roberta-base"
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        text = "A detailed report with independent sources. " * 200
        chunks = pack_text_chunks(tokenizer, [text, text, "Short text."], 512)
        self.assertEqual(chunks["mapping"], [0, 0, 1])
        entries = [x for x in chunks["entries"] if x["owner"] == 0]
        self.assertGreater(len(entries), 1)
        self.assertTrue(all(len(x["input_ids"]) <= 512 for x in entries))
        content = [token for x in entries for token, keep in zip(x["input_ids"], x["content_mask"]) if keep]
        self.assertEqual(content, tokenizer.encode(text, add_special_tokens=False))

    def test_retry_alias_and_numeric_ids_keep_parent_chain(self):
        reasoner = LegacyReasoner(None)
        record = {"id": "n", "title": "title", "text": "body",
                  "posts": [{"id": "123", "text": "first"},
                            {"id": "456", "text": "second", "parent_id": "123"}]}
        _, aliases = reasoner.compact_retry_prompt(record, "fake")
        expected = [["n", "123", "456"]]
        self.assertEqual(reasoner.reconstruct_paths(
            reasoner.expand_retry_nodes([["post_1"]], aliases), record), expected)
        self.assertEqual(reasoner.reconstruct_paths([["456"]], record), expected)

    def test_equal_titles_do_not_merge_distinct_bodies(self):
        rows = {str(i): {"record": {"title": "Same headline", "text": "Different article " + str(i)}}
                for i in range(2)}
        self.assertEqual(len(components(rows)), 2)

    def test_deduplication_conflicts_and_stratified_split(self):
        with tempfile.TemporaryDirectory(dir=config.MILKZ) as directory:
            source = Path(directory) / "source"
            for split in ("train", "val", "test"):
                (source / split).mkdir(parents=True)

            def write(sid, label, count, split, body=None, title=None):
                record = {"id": sid, "title": title or sid, "text": body or ("article " + sid),
                          "source": "gossipcop", "label": label,
                          "posts": [{"id": str(i), "text": "post"} for i in range(count)]}
                (source / split / (sid + ".json")).write_text(json.dumps(record))

            for label in ("fake", "real"):
                for i in range(40):
                    write(label + str(i), label, [4, 10, 100, 1000][i % 4], "train" if i < 30 else "val")
            write("test", "real", 10, "test", title="test title", body="fixed test content")
            write("overlap", "real", 10, "train", title="test title", body="fixed test content")
            conflict = " ".join(["conflicting"] * 45)
            write("conflict_a", "fake", 10, "train", body=conflict)
            write("conflict_b", "real", 10, "val", body=conflict)
            write("short", "fake", 1, "val")
            output = Path(directory) / "output"
            result = prepare(source, None, output)
            self.assertTrue(result["test_unchanged"])
            self.assertEqual(result["excluded"]["conflicting_labels_same_content"], 2)
            self.assertEqual(result["excluded"]["content_overlaps_fixed_test"], 1)
            self.assertEqual(result["excluded"]["too_few_nonempty_posts"], 1)
            manifest = json.loads((output / "split_manifest.json").read_text())
            self.assertEqual(sum(len(v) for v in manifest["splits"].values()), 81)
            for split in ("train", "val"):
                for entry in manifest["splits"][split]:
                    record = json.loads((output / entry["path"]).read_text())
                    self.assertEqual(record["preprocessing"]["split"], split)


if __name__ == "__main__":
    unittest.main()
