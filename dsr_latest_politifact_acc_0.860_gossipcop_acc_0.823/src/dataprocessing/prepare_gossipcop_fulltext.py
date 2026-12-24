import argparse
import json
from collections import Counter
from pathlib import Path

from config import MILKZ
from dataprocessing.input_quality import article_body_issue


REVIEWED_RECOVERIES = {"gossipcop-2932564057", "gossipcop-9202141658"}


def excluded_reason(record):
    if issue := article_body_issue(record):
        return issue
    if record.get("preprocessing", {}).get("body_source") == "v5_verified_recovery" and record["id"] not in REVIEWED_RECOVERIES:
        return "original_article_recovery_not_established"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    source, output = args.source_run.resolve(), args.output_run.resolve()
    milkz = MILKZ
    if not source.is_relative_to(milkz) or not output.is_relative_to(milkz) or output == milkz or source == output:
        raise ValueError("Use separate run directories inside milkz")
    if not args.check_only and output.exists():
        raise FileExistsError(output)
    original_path = source / "inputs/split_manifest_representative_grouped.json"
    manifest = json.loads(original_path.read_text())
    rows, excluded, counts = [], {}, Counter()
    for split, entries in manifest["splits"].items():
        for item in entries:
            record = json.loads((source / "inputs" / item["path"]).read_text())
            if reason := excluded_reason(record):
                excluded[item["id"]] = reason
                continue
            if record["id"] != item["id"] or record["label"] != item["label"]:
                raise ValueError("Input ID or label differs")
            rows.append((split, item, record))
            counts[split + "/" + item["label"]] += 1
    result = {"news": len(rows), "excluded_news": len(excluded), "split_labels": dict(counts),
              "exclusion_reasons": dict(Counter(excluded.values())), "training_started": False}
    if args.check_only:
        print(json.dumps(result), flush=True)
        return
    (output / "inputs/records").mkdir(parents=True)
    for name in ("logs", "bki/text", "bki/vectors", "tmp", "pilot10"):
        (output / name).mkdir(parents=True, exist_ok=True)
    selected = dict(manifest, splits={split: [] for split in manifest["splits"]})
    selected["quality_policy"] = {"version": "original-article-fulltext-v2",
                                  "parent_manifest": str(original_path),
                                  "retained_splits_unchanged": True, "excluded": excluded}
    for split, item, record in rows:
        metadata = record["preprocessing"]
        metadata.update(source_split=split, split=split, data_repair_version="gossipcop-curated-v8",
                        evidence_paths_generated=False, evidence_origin="pending_fulltext_refresh")
        metadata.pop("evidence_input_policy", None)
        metadata.pop("evidence_body_context", None)
        if metadata.get("body_source") == "v5_verified_recovery":
            metadata["article_body_review"] = "original_publisher_article_content"
        record["evidence_subset"] = {"fake_agent_paths": [], "real_agent_paths": []}
        (output / "inputs" / item["path"]).write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        selected["splits"][split].append(item)
    (output / "inputs/split_manifest.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    repo = Path(__file__).resolve().parents[2]
    env = [
        "source " + str(repo / "src/scripts/runtime_env.sh"),
        "export DSR_DATASET=gossipcop",
        "export DSR_DATA_ROOT=" + str(output / "inputs"),
        "export DSR_RUN=" + str(output),
        "export DSR_BKI_ROOT=" + str(output / "bki"),
        "export DSR_MANIFEST=" + str(output / "inputs/split_manifest.json"),
        "export DSR_PRETRAINED_ROOT=" + str(repo / "pretrained_models"),
        "export DSR_INPUT_POLICY=legacy-data-repaired-v2",
        "export DSR_INPUT_POLICY_DATASET=gossipcop",
        "export DSR_TEXT_ENCODING=chunked",
        "export DSR_TEXT_CHUNK_TOKENS=512",
        "export DSR_TEXT_CHUNK_BATCH_SIZE=1",
        "export TMPDIR=" + str(output / "tmp"),
    ]
    (output / "env.sh").write_text("\n".join(env) + "\n", encoding="utf-8")
    result.update(status="INPUTS_PREPARED", phase="pilot10", bki_pending=len(rows), evidence_pending=len(rows))
    (output / "state.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
