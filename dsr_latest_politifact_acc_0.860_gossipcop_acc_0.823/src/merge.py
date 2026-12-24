"""由于dataset_load.py与offline_reasoning.py在对数据的调用上存在可能的错误，将生成后的证据图合并进新闻图JSON"""
import argparse
from pathlib import Path
from config import BASE
from utils import records, graph_path, evidence_path, read_json, save_json, output_path
from dataprocessing.graphs import validate_graph, validate_path

def merge_evidence(source_root, evidence_root, output_root):
    if Path(source_root).resolve() != BASE:
        raise ValueError("Use the protected data root")
    target_root = output_path(output_root)
    if target_root.exists() or target_root == BASE or target_root.is_relative_to(BASE):
        raise ValueError("Export must use a new directory outside protected inputs")
    pending = []
    for split, item, record in records():
        # offline_reasoning.py 使用文件名作为分片键。
        key = Path(item["path"]).stem
        if key != record["id"]:
            raise ValueError("Frozen filename and news ID differ")
        graph = read_json(graph_path(key))
        validate_graph(graph)
        evidence = read_json(Path(evidence_root) / (key + ".json"))
        if evidence.get("status") != "PASS" or evidence["graph_sha256"] != graph["sha256"]:
            raise ValueError("Evidence is missing or stale: " + key)
        for direction in ("fake", "real"):
            for path in evidence[direction]["paths"]:
                validate_path(graph, path)
        pending.append((split, key, dict(record, graph=graph, evidence=evidence)))
    target_root.mkdir(parents=True, exist_ok=False)
    for split, key, record in pending:
        save_json(target_root / "fakeddit" / split / (key + ".json"), record)
    return len(pending)

def main():
    from config import DATA_ROOT, EVIDENCE_PATHS_DIR
    parser = argparse.ArgumentParser(description="Optional export; training reads sidecars without copying news")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    count = merge_evidence(DATA_ROOT, EVIDENCE_PATHS_DIR, args.output_root)
    print(f"Exported {count} records")

if __name__ == "__main__":
    main()
