import argparse
import json

# --- Dynamic Path Configuration ---
def run_evaluation(argv=None):
    # ================= Configuration =================
    p = argparse.ArgumentParser()
    # Update this path to the specific checkpoint you want to evaluate
    # Supply the checkpoint from the actual Fakeddit run.
    p.add_argument("--checkpoint", required=True)
    # This entry evaluates only the frozen Fakeddit experiment
    p.add_argument("--split", choices=("train", "val", "test"))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", required=True)
    # =================================================
    a = p.parse_args(argv)
    if a.pilot:
        import os
        from pathlib import Path
        os.environ["DSR_RUN"] = str(Path(__file__).resolve().parent.parent / "artifacts/runtime/dsr_v2_20261023/pilot10")
    # 2. Split Logic (Sync with train.py)
    #val_size = len(full_test_raw) // 2
    #test_size = len(full_test_raw) - val_size
    #_, test_ds = random_split(full_test_raw, [val_size, test_size], generator=torch.Generator().manual_seed(SEED))
    a.split = a.split or ("train" if a.pilot else "test")
    if a.pilot and a.split != "train":
        raise ValueError("Pilot evaluation only uses the frozen ten training samples")
    # Add project root to sys.path to import config.py
    from config import RUN
    from utils import bootstrap, output_path, save_json, read_json
    bootstrap()
    from validation import validate_artifacts
    from utils import records
    import torch
    from torch.utils.data import DataLoader
    # Import local modules
    from dataset_loader import DialectiGraphDataset
    from models.judge_agent import JudgeAgent
    from checkpoints import load_checkpoint, runtime_contract
    from train import evaluate
    value = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or value.get("schema") != "dsr-trainable-v1":
        raise ValueError("Old architecture checkpoint cannot be loaded")
    config = value["config"]
    evidence_format = config.get("evidence_format", "sidecar")
    validate_artifacts(records("train", 10) if a.pilot else records(), pilot=a.pilot, evidence_format=evidence_format)
    if value.get("purpose") != "training" and not a.pilot:
        raise ValueError("Diagnostic checkpoint cannot report final test performance")
    # 3. Initialize Model
    # --- Precision Alignment ---
    # Keep classifier FP32
    model = JudgeAgent(a.device, lora_r=config["lora_r"], lora_alpha=config["lora_alpha"], evidence_format=evidence_format).eval()
    # 4. Load Weights
    load_checkpoint(a.checkpoint, model)
    # 1. Load Dataset
    loader = DataLoader(DialectiGraphDataset(split=a.split, limit=10 if a.pilot else 0, evidence_format=evidence_format), batch_size=config["batch_size"], shuffle=False, collate_fn=DialectiGraphDataset.collate_fn, num_workers=0)
    # 5. Inference
    # Move batch to device and match dtype
    # 6. Statistics
    metrics, rows = evaluate(model, loader, a.device, config["aux_weight"])
    target = output_path(a.output)
    if target.exists():
        raise FileExistsError("Evaluation output already exists")
    # 8. Save Results
    save_json(target, {"contract": runtime_contract(evidence_format), "diagnostic_only": a.pilot, "warning": "Random task heads: functional evaluation, not research accuracy." if a.pilot else None, "split": a.split, "checkpoint": a.checkpoint, "metrics": metrics, "predictions": rows})
    # 7. Print Report
    print(json.dumps(metrics), flush=True)

if __name__ == "__main__":
    run_evaluation()
