import os
import sys
import argparse
import json
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare the selected dataset graph, evidence and background artifacts")
    parser.add_argument("--evidence-format", choices=("sidecar", "legacy"), default="sidecar")
    parser.add_argument("--phase", choices=("inventory", "topics", "graphs", "bki-text", "bki-vectors", "evidence", "validate"), default="evidence")
    from arguments import add_data_arguments, configure_runtime, check_data
    add_data_arguments(parser)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--pilot", action="store_true")
    scope.add_argument("--full", action="store_true")
    parser.add_argument("--device", default=os.environ.get("DSR_DEVICE", "cuda:0"))
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--cache-images", action="store_true")
    parser.add_argument("--navigator", choices=("beam", "mcts_local", "mcts_marginal"),
                        default=os.environ.get("DSR_NAVIGATOR", "beam"))
    parser.add_argument("--sample-id", action="append", default=[], help="Run only the specified sample IDs")
    parser.add_argument("--acquisition-call-budget", type=int, default=20)
    parser.add_argument("--mcts-simulations", type=int,
                        default=int(os.environ.get("DSR_MCTS_SIMULATIONS", "8")))
    parser.add_argument("--mcts-rollout-depth", type=int,
                        default=int(os.environ.get("DSR_MCTS_ROLLOUT_DEPTH", "3")))
    #这里好像是乱的
    parser.add_argument("--shard", "--shard_id", type=int, default=0)
    parser.add_argument("--shards", "--num_shards", type=int, default=1)
    args = parser.parse_args(argv)
    configure_runtime(args, pilot=args.pilot)
    if check_data(args):
        return
    if not (args.pilot or args.full):
        parser.error("Choose --pilot or --full")
    from utils import bootstrap, records
    # --- Resource Optimization ---
    bootstrap()
    # Filter files to run
    items = list(records("train" if args.pilot else None, 10 if args.pilot else 0, args.shard, args.shards))
    if args.sample_id:
        selected_ids = set(args.sample_id)
        items = [item for item in items if item[2]["id"] in selected_ids]
        if {item[2]["id"] for item in items} != selected_ids:
            parser.error("Requested sample IDs are missing from the selected scope")
    if args.phase == "inventory":
        from data_catalog import data_summary
        result = data_summary()
    elif args.phase == "topics":
        if args.shards != 1:
            raise ValueError("Topic fitting requires one process")
        from dataprocessing.topics import fit_topics
        result = fit_topics(10 if args.pilot else 0)
    elif args.phase == "graphs":
        if args.evidence_format == "legacy":
            if args.pilot or args.shards != 1:
                parser.error("Prepare legacy input splits with --full and one process per dataset")
            from config import RUN
            from dataprocessing.prepare_legacy import prepare_inputs
            result = prepare_inputs(items, RUN / "inputs")
        else:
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
        if args.evidence_format == "legacy":
            from agents.legacy import LegacyReasoner, generate_legacy_evidence
            result = generate_legacy_evidence(LegacyReasoner(VisionLanguage(args.device)), items)
        elif args.navigator == "mcts_marginal":
            from agents.marginal_utility import MarginalUtilityNavigator, generate_acquisitions
            navigator = MarginalUtilityNavigator(
                VisionLanguage(args.device), args.mcts_simulations, args.mcts_rollout_depth,
                args.acquisition_call_budget,
            )
            result = generate_acquisitions(navigator, items)
        else:
            from agents.navigation import generate_evidence
            if args.navigator == "mcts_local":
                from agents.mcts_pool import MCTSPoolNavigator
                navigator = MCTSPoolNavigator(
                    VisionLanguage(args.device),
                    simulations=args.mcts_simulations,
                    rollout_depth=args.mcts_rollout_depth,
                    batch_size=args.batch_size,
                    cache_images=args.cache_images,
                )
            else:
                from agents.navigation import Navigator
                navigator = Navigator(VisionLanguage(args.device), batch_size=args.batch_size, cache_images=args.cache_images)
            result = generate_evidence(navigator, items)
    else:
        result = {"status": "PASS", "scope": "pilot10" if args.pilot else "full", "count": len(items), "training_started": False}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if result.get("status") != "PASS":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
