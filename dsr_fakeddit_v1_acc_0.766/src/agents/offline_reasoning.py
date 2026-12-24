import os
import sys
import argparse
import json
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare frozen Fakeddit graph, evidence and background artifacts")
    parser.add_argument("--phase", choices=("inventory", "topics", "graphs", "bki-text", "bki-vectors", "evidence", "validate"), default="evidence")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--pilot", action="store_true")
    scope.add_argument("--full", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--cache-images", action="store_true")
    #这里好像是乱的
    parser.add_argument("--shard", "--shard_id", type=int, default=0)
    parser.add_argument("--shards", "--num_shards", type=int, default=1)
    args = parser.parse_args(argv)
    if args.pilot:
        os.environ["DSR_RUN"] = str(SRC.parent / "artifacts/runtime/dsr_v2_20261023/pilot10")
    from utils import bootstrap, records, protected_inventory
    # --- Resource Optimization ---
    bootstrap()
    # Filter files to run
    items = list(records("train" if args.pilot else None, 10 if args.pilot else 0, args.shard, args.shards))
    if args.phase == "inventory":
        result = protected_inventory()
    elif args.phase == "topics":
        if args.shards != 1:
            raise ValueError("Topic fitting requires one process")
        from dataprocessing.topics import fit_topics
        result = fit_topics(10 if args.pilot else 0)
    elif args.phase == "graphs":
        from dataprocessing.topics import TopicModel
        from dataprocessing.graphs import build_graphs
        result = build_graphs(items, TopicModel())
    elif args.phase == "bki-text":
        from agents.language import VisionLanguage
        from agents.background import generate_background
        result = generate_background(VisionLanguage(args.device), items)
    elif args.phase == "bki-vectors":
        if args.shards != 1:
            raise ValueError("Background encoding requires one merge process")
        from agents.language import TextEmbedding
        from agents.background import encode_background
        result = encode_background(TextEmbedding(args.device), items)
    elif args.phase == "evidence":
        from agents.language import VisionLanguage
        from agents.navigation import Navigator, generate_evidence
        result = generate_evidence(Navigator(VisionLanguage(args.device), batch_size=args.batch_size, cache_images=args.cache_images), items)
    else:
        from validation import validate_artifacts
        result = validate_artifacts(items, pilot=args.pilot, navigator_batch_size=args.batch_size)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if result.get("status") != "PASS":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
