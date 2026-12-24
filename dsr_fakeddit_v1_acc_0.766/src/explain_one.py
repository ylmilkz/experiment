import json
import argparse

EXPLAIN_PROMPT = "Explain a prediction using only the supplied claim, image, background and selected opposing paths. Output a JSON object with four keys: supporting, refuting, uncertainty, summary. supporting and refuting are arrays of objects with path_id and text; uncertainty and summary are strings. Use at most two existing real:* path IDs for supporting and two existing fake:* IDs for refuting. State observations, not proof. Empty arrays are allowed when no path provides usable evidence. Keep all explanatory text together under 160 English words. The predicted label is not known truth. Do not invent paths, sources or verification. Attention is not causal importance. Do not repeat the input object."

def validate_explanation(value, payload):
    required = {"supporting", "refuting", "uncertainty", "summary"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("Explanation must have supporting, refuting, uncertainty and summary")
    texts = []
    for field, branch in (("supporting", "real"), ("refuting", "fake")):
        rows = value[field]
        if not isinstance(rows, list) or len(rows) > 2:
            raise ValueError("Explanation cites too many paths")
        allowed = {p["path_id"] for p in payload["paths"][branch]}
        seen = set()
        for item in rows:
            if not isinstance(item, dict) or set(item) != {"path_id", "text"}:
                raise ValueError("Evidence explanation fields differ")
            if item["path_id"] not in allowed or item["path_id"] in seen or not isinstance(item["text"], str) or not item["text"].strip():
                raise ValueError("Invalid, duplicate or wrong-branch explanation citation")
            seen.add(item["path_id"])
            texts.append(item["text"])
    for field in ("uncertainty", "summary"):
        if not isinstance(value[field], str) or not value[field].strip():
            raise ValueError("Explanation must state uncertainty and a summary")
        texts.append(value[field])
    words = len(" ".join(texts).split())
    if not 1 <= words <= 160:
        raise ValueError("Explanation word budget exceeded: " + str(words))
    return words

def render_explanation(value):
    parts = ["Supporting: " + (" ".join("[" + x["path_id"] + "] " + x["text"] for x in value["supporting"]) or "No usable supporting path was cited."),
             "Refuting: " + (" ".join("[" + x["path_id"] + "] " + x["text"] for x in value["refuting"]) or "No usable refuting path was cited."),
             "Uncertainty: " + value["uncertainty"], "Summary: " + value["summary"]]
    return "\n".join(parts)

def explanation_context(payload):
    lines = ["Claim: " + payload["title"], "Model prediction, not known truth: " + json.dumps(payload["prediction"]),
             "Cached background, not independently verified: " + payload["background"]]
    for branch in ("real", "fake"):
        lines.append(("Verifier" if branch == "real" else "Debunker") + " candidate paths:")
        for path in payload["paths"][branch]:
            parts = []
            for node in path["nodes"]:
                content = node.get("text", "")[:200] if node["type"] in ("news", "post", "topic") else ("Associated image" if node["type"] == "image" else "User profile with potentially missing attributes")
                parts.append(node["type"] + ": " + content)
            lines.append("[" + path["path_id"] + "] " + " -> ".join(parts))
    return "\n".join(lines)

def bounded_text(text, words):
    text = " ".join(text.strip().split())
    if not text:
        raise ValueError("Empty generated explanatory text")
    if len(text.split()) <= words:
        return text
    return " ".join(text.split()[:words]) + "..."

def generate_grounded_explanation(vlm, images, payload):
    from agents.language import json_response
    context = explanation_context(payload)
    # Append trigger text to guide the reasoning output
    text = vlm.generate(images, context + "\nReturn only the explanation JSON with supporting/refuting arrays and uncertainty/summary strings.", 768, system_prompt=EXPLAIN_PROMPT)
    try:
        value = json_response(text)
        words = validate_explanation(value, payload)
        return value, render_explanation(value), words, "structured_json"
    except ValueError:
        pass
    value = {"supporting": [], "refuting": [], "uncertainty": "These are model-selected candidate paths, not verified facts. Missing original body or profile attributes and generated background can limit reliability.", "summary": ""}
    for field, branch in (("supporting", "real"), ("refuting", "fake")):
        for path in payload["paths"][branch][:2]:
            path_context = explanation_context(dict(payload, paths={"real": [path] if branch == "real" else [], "fake": [path] if branch == "fake" else []}))
            reason = vlm.generate(images, path_context + "\nIn twelve English words, describe what this candidate path contributes or fails to establish. No JSON, no final truth verdict.", 64,
                                  system_prompt="Explain only supplied evidence. Do not invent events, sources or verification. Candidate evidence is not proof.")
            value[field].append({"path_id": path["path_id"], "text": bounded_text(reason, 20)})
    summary = vlm.generate(images, context + "\nIn twenty English words, summarize the uncertainty of this model prediction. It is not verified truth. No JSON.", 64,
                           system_prompt="Summarize the supplied model prediction and opposing evidence without claiming factual verification.")
    value["summary"] = bounded_text(summary, 28)
    words = validate_explanation(value, payload)
    return value, render_explanation(value), words, "per_path_bounded_text"

# Helper to decode and print evidence path content
def explanation_payload(sample, weights, prediction, graph, evidence, background):
    branches = {}
    for direction in ("fake", "real"):
        ranked = sorted(enumerate(evidence[direction]["paths"]), key=lambda x: -float(weights[direction][0, x[0]]))
        branches[direction] = [{"path_id": direction + ":" + str(i), "attention": float(weights[direction][0, i]),
                                "nodes": [dict(graph["nodes"][nid], id=nid) for nid in path["node_ids"]], "edge_ids": path["edge_ids"]}
                               for i, path in ranked]
    return {"id": sample["id"], "title": sample["title"], "prediction": prediction, "background": background["text"], "paths": branches}

# --- Dynamic Path Configuration ---
def run_explanation(argv=None):
    # ================= Configuration =================
    p = argparse.ArgumentParser()
    # Path to the specific checkpoint for analysis
    p.add_argument("--checkpoint", required=True)
    # News ID to analyze
    p.add_argument("--id", required=True)
    p.add_argument("--split", choices=("train", "val", "test"))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--vlm-device", default="cuda:1")
    p.add_argument("--output", required=True)
    # =================================================
    a = p.parse_args(argv)
    if a.pilot:
        import os
        from pathlib import Path
        os.environ["DSR_RUN"] = str(Path(__file__).resolve().parent.parent / "artifacts/runtime/dsr_v2_20261023/pilot10")
    a.split = a.split or ("train" if a.pilot else "test")
    if a.pilot and a.split != "train":
        raise ValueError("Pilot explanation only uses the frozen ten training samples")
    # Add project root to sys.path to import config.py and local modules
    from config import BKI_ROOT, RUN, SRC
    from utils import bootstrap, output_path, read_json, graph_path, evidence_path, save_json, records
    bootstrap()
    from validation import validate_artifacts
    import torch
    from dataset_loader import DialectiGraphDataset
    from models.judge_agent import JudgeAgent, move_batch
    from checkpoints import load_checkpoint
    from agents.language import VisionLanguage
    # 2. Setup Dataset Loader
    raw_checkpoint = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(raw_checkpoint, dict) or raw_checkpoint.get("schema") != "dsr-trainable-v1":
        raise ValueError("Old architecture checkpoint cannot be loaded")
    evidence_format = raw_checkpoint["config"].get("evidence_format", "sidecar")
    validate_artifacts(records("train", 10) if a.pilot else records(), pilot=a.pilot, evidence_format=evidence_format)
    dataset = DialectiGraphDataset(split=a.split, limit=10 if a.pilot else 0, evidence_format=evidence_format)
    # 1. Locate the specific JSON file
    index = next((i for i, (_, item, _) in enumerate(dataset.rows) if item["id"] == a.id), None)
    if index is None:
        raise ValueError("ID not in selected frozen split")
    # Select only the requested sample from the frozen split
    sample = dataset[index]
    # Move sub-modules to device and align dtypes
    batch = move_batch(DialectiGraphDataset.collate_fn([sample]), a.device)
    cfg = raw_checkpoint["config"]
    if raw_checkpoint.get("purpose") != "training" and not a.pilot:
        raise ValueError("Diagnostic checkpoint is only allowed with --pilot")
    # 3. Initialize Model
    model = JudgeAgent(a.device, lora_r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], evidence_format=evidence_format).eval()
    # 4. Load Weights with Mismatch Protection
    # Check trainable tensor names and shapes before loading
    load_checkpoint(a.checkpoint, model)
    # Detect target precision (BFloat16 or Float16)
    # 5. Execute Inference
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        logits, _, _, weights = model(batch["news_input_ids"], batch["news_attention_mask"], batch["fake_path_data"], batch["real_path_data"], batch["internal_embs"])
    probability = float(logits.float().softmax(-1)[0, 1])
    prediction = {"label": "fake" if probability >= 0.5 else "real", "prob_fake": probability}
    background = read_json(BKI_ROOT / "text" / (a.id + ".json"))
    if evidence_format == "legacy":
        branches = {}
        for direction in ("fake", "real"):
            ranked = sorted(enumerate(sample[direction]), key=lambda x: -float(weights[direction][0, x[0]]))
            branches[direction] = [{"path_id": direction + ":" + str(i), "attention": float(weights[direction][0, i]),
                                    "nodes": [dict(node, id=node["node_id"]) for node in path],
                                    "edges": [{"source": path[j - 1]["node_id"], "target": node["node_id"], "type": node["incoming_type"]}
                                              for j, node in enumerate(path) if j]}
                                   for i, path in ranked]
        payload = {"id": sample["id"], "title": sample["title"], "prediction": prediction,
                   "background": background["text"], "paths": branches}
    else:
        graph, evidence = read_json(graph_path(a.id)), read_json(evidence_path(a.id))
        payload = explanation_payload(sample, weights, prediction, graph, evidence, background)
    del model
    torch.cuda.empty_cache()
    record = dataset.rows[index][2]
    images = [str((SRC / image["path"]).resolve()) for image in record.get("images", [])]
    # Generate Natural Language Explanation
    structured, text, words, generation_mode = generate_grounded_explanation(VisionLanguage(a.vlm_device), images, payload)
    target = output_path(a.output)
    if target.exists():
        raise FileExistsError("Explanation output exists")
    from checkpoints import runtime_contract
    save_json(target, {"contract": runtime_contract(evidence_format), "citation_and_length_checks": "PASS", "generation_mode": generation_mode, "explanation_words": words, "structured": structured, "diagnostic_only": a.pilot, "input": payload, "explanation": text, "checkpoint": a.checkpoint,
                       "caution": "Generated explanation requires factual review; attention is not a causal explanation."})
    # 6. Print Visual Analysis Report
    print(json.dumps({"id": a.id, "prediction": prediction, "output": str(target)}), flush=True)

if __name__ == "__main__":
    run_explanation()
