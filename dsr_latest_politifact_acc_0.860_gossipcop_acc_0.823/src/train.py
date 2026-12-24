import os
import json
import math
import time
import argparse
from datetime import datetime, timedelta
from pathlib import Path

#参数
def get_args(argv=None):
    p = argparse.ArgumentParser(description="Train a selected dataset")
    from arguments import add_data_arguments
    add_data_arguments(p)
    # Path parameters using config.py defaults
    p.add_argument("--llm-path", "--llm_path", default=None)
    p.add_argument("--output-dir", "--output_dir", default=None)
    #？？？？？
    p.add_argument("--grad-accum-steps", "--grad_accum_steps", type=int, default=None)
    p.add_argument("--device", default=os.environ.get("DSR_DEVICE", "cuda:0"))
    p.add_argument("--evidence-format", choices=("sidecar", "legacy"), default="sidecar")
    # Training hyperparameters
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--min-epochs", type=int, default=1)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", "--batch_size", type=int, default=1)
    p.add_argument("--effective-batch-size", "--effective_batch_size", type=int, default=80)
    # Optimizer settings
    p.add_argument("--lr-head", "--lr_head", type=float, default=5e-5)
    p.add_argument("--lr-lora", "--lr_lora", type=float, default=2e-5)
    p.add_argument("--weight-decay", "--weight_decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", "--max_grad_norm", type=float, default=1.0)
    p.add_argument("--warmup-ratio", "--warmup_ratio", type=float, default=0.1)
    p.add_argument("--aux-weight", "--aux_weight", type=float, default=0.3)
    # LoRA settings
    p.add_argument("--lora-r", "--lora_r", type=int, default=16)
    p.add_argument("--lora-alpha", "--lora_alpha", type=int, default=32)
    # System settings
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--resume")
    p.add_argument("--best-resume", "--best_resume")
    p.add_argument("--check-only", "--check_only", action="store_true")
    a = p.parse_args(argv)
    if a.seed < 1:
        p.error("Seed must be positive")
    if min(a.epochs, a.min_epochs, a.patience, a.batch_size, a.effective_batch_size, a.lora_r, a.lora_alpha) < 1 or a.min_epochs > a.epochs:
        p.error("Positive integer settings required and min-epochs must not exceed epochs")
    if not 0 <= a.warmup_ratio < 1 or a.aux_weight < 0 or min(a.lr_head, a.lr_lora) <= 0 or a.max_grad_norm <= 0:
        p.error("Invalid optimization settings")
    return a

#看到这里2026.10.14
def training_settings(args):
    return {k: v for k, v in vars(args).items() if k not in ("resume", "best_resume", "check_only", "device", "data_root", "llm_path", "output_dir", "grad_accum_steps", "manifest", "run_dir", "bki_root", "pretrained_root", "image_root", "check_data")}

# Frozen Fakeddit statistics
def metrics_bundle(rows):
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score, roc_auc_score
    if not rows or len({x["id"] for x in rows}) != len(rows):
        raise ValueError("Missing or duplicate evaluation rows")
    labels = [x["label"] for x in rows]
    probs = [x["prob_fake"] for x in rows]
    preds = [int(x >= 0.5) for x in probs]
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average="binary", pos_label=1, zero_division=0)
    mp, mr, _, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"count": len(rows), "Acc": float(accuracy_score(labels, preds)), "Macro-F1": float(f1_score(labels, preds, average="macro", zero_division=0)),
            "Precision": float(p), "Recall": float(r), "F1_fake": float(f), "Macro-Precision": float(mp), "Macro-Recall": float(mr),
            "AUC": float(roc_auc_score(labels, probs)) if len(set(labels)) == 2 else None, "loss": float(np.mean([x["loss"] for x in rows]))}

def loss_per_sample(outputs, batch, aux_weight):
    import torch
    import torch.nn.functional as F
    # Loss calculation
    logits, af, ar, _ = outputs
    loss = F.cross_entropy(logits.float(), batch["labels"], reduction="none")
    for direction, aux, role in (("fake", af, 1), ("real", ar, 0)):
        present = batch[direction + "_path_data"]["path_mask"].any(-1).float()
        mask = batch[direction + "_path_data"]["path_mask"].float()
        if aux.ndim != 3 or aux.shape[:2] != mask.shape:
            raise ValueError("Auxiliary logits must align with individual paths")
        target = torch.full(mask.shape, role, dtype=torch.long, device=aux.device)
        path_loss = F.cross_entropy(aux.float().transpose(1, 2), target, reduction="none")
        loss = loss + aux_weight * (path_loss * mask).sum(-1) / mask.sum(-1).clamp_min(1) * present
    return loss

def evaluate(model, loader, device, aux_weight=0.3, accelerator=None):
    import torch
    from models.judge_agent import move_batch
    model.eval()
    rows = []
    with torch.inference_mode():
        for batch in loader:
            batch = move_batch(batch, device)
            with torch.autocast("cuda", dtype=torch.float16):
                outputs = model(batch["news_input_ids"], batch["news_attention_mask"], batch["fake_path_data"], batch["real_path_data"], batch["internal_embs"])
                loss = loss_per_sample(outputs, batch, aux_weight)
                probs = outputs[0].float().softmax(-1)[:, 1]
            if not torch.isfinite(loss).all() or not torch.isfinite(probs).all():
                raise ValueError("Nonfinite evaluation output")
            local = [{"id": sid, "label": int(y), "prob_fake": float(prob), "loss": float(l)}
                     for sid, y, prob, l in zip(batch["ids"], batch["labels"].cpu(), probs.cpu(), loss.cpu())]
            # Gather metrics across GPUs
            rows.extend(accelerator.gather_for_metrics(local, use_gather_object=True) if accelerator else local)
    return metrics_bundle(rows), rows

# --- Dynamic Path Configuration ---
def prepare_distributed_model(model):
    import torch
    ignored = [name for name, parameter in model.named_parameters() if not parameter.requires_grad]
    torch.nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(model, ignored)

def train(argv=None):
    args = get_args(argv)
    from arguments import configure_runtime, check_data
    configure_runtime(args)
    if check_data(args):
        return
    # Add project root to sys.path to import config.py
    from config import RUN
    from utils import bootstrap, save_json, output_path, check_space
    # --- 1. Environment Robustness ---
    #显卡显存分配策略
    bootstrap()
    from config import LLM_PATH
    if args.llm_path is not None and Path(args.llm_path).resolve() != Path(LLM_PATH):
        raise ValueError("Judge weights differ from the validated experiment")
    config = training_settings(args)
    if args.check_only:
        print(json.dumps({"status": "PASS", "training_started": False, "settings": config}), flush=True)
        return
    import torch
    from torch.utils.data import DataLoader
    #管理gpu
    from accelerate import Accelerator, DistributedDataParallelKwargs, InitProcessGroupKwargs
    from accelerate.utils import set_seed, broadcast_object_list, GradScalerKwargs
    from transformers import get_linear_schedule_with_warmup
    # Local imports
    from dataset_loader import DialectiGraphDataset
    from models.judge_agent import JudgeAgent
    from checkpoints import save_checkpoint, load_checkpoint, runtime_contract
    world = int(os.environ.get("WORLD_SIZE", "1"))
    divisor = args.batch_size * world
    if args.effective_batch_size % divisor:
        raise ValueError("Effective batch size must be divisible by local batch size times GPU processes")
    accumulation = args.effective_batch_size // divisor
    if args.grad_accum_steps is not None and args.grad_accum_steps != accumulation:
        raise ValueError("Accumulation differs from the requested effective batch size")
    # DDP stability config
    # Increase timeout to 2 hours for large model synchronization
    accelerator = Accelerator(gradient_accumulation_steps=accumulation, mixed_precision="fp16",
                              kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True), InitProcessGroupKwargs(timeout=timedelta(seconds=7200)), GradScalerKwargs(init_scale=128.0)])
    device = accelerator.device if world > 1 else torch.device(args.device)
    if world == 1:
        accelerator.state.device = device
    if device.type != "cuda":
        raise ValueError("The quantized Judge requires a CUDA device")
    torch.cuda.set_device(device)
    set_seed(args.seed)
    accelerator.wait_for_everyone()
    run_root = output_path(args.output_dir or RUN / "training")
    # Directory sync logic
    run = str(output_path(run_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))) if accelerator.is_main_process else None
    run = Path(broadcast_object_list([run])[0])
    if accelerator.is_main_process:
        run.mkdir(parents=True, exist_ok=False)
        if args.best_resume:
            best_source = Path(args.best_resume).resolve()
            if not best_source.is_relative_to(RUN) or not best_source.is_file():
                raise ValueError("Invalid best-resume checkpoint")
            import shutil
            shutil.copy2(best_source, run / "best.pt")
        save_json(run / "config.json", dict(config, world_size=world, accumulation=accumulation,
                                            effective_batch_size=divisor * accumulation, contract=runtime_contract(args.evidence_format)))
    accelerator.wait_for_everyone()
    #这里分数据集需要考虑一下line197
    # --- Dataset Splitting (Val from Test) ---
    # 50/50 split for validation and final testing
    #val_size = len(full_test_raw) // 2
    #test_size = len(full_test_raw) - val_size
    #t(full_test_raw, [val_size, test_size], generator=torch.Generator().manual_seed(args.seed))
    #val_ds, test_ds = split_balanced_holdout(full_test_raw, seed=3407)
    datasets = {s: DialectiGraphDataset(split=s, evidence_format=args.evidence_format) for s in ("train", "val", "test")}
    from data_catalog import split_sizes
    expected = split_sizes()
    if {s: len(ds) for s, ds in datasets.items()} != expected:
        raise ValueError("Frozen dataset sizes differ")
    loaders = {s: DataLoader(ds, batch_size=args.batch_size, shuffle=s == "train", num_workers=0, collate_fn=DialectiGraphDataset.collate_fn)
               for s, ds in datasets.items()}
    # Model init
    print(json.dumps({"phase": "loading_model", "rank": accelerator.process_index, "run": str(run)}), flush=True)
    model = JudgeAgent(str(device), lora_r=args.lora_r, lora_alpha=args.lora_alpha, evidence_format=args.evidence_format)
    # Param grouping for specialized learning rates
    lora = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    heads = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    if not lora or not heads:
        raise ValueError("Empty optimizer group")
    optimizer = torch.optim.AdamW([{"params": lora, "lr": args.lr_lora}, {"params": heads, "lr": args.lr_head}], weight_decay=args.weight_decay)
    #total_steps = (len(train_loader) * args.epochs) // args.grad_accum_steps
    per_rank_batches = math.ceil(len(loaders["train"]) / world)
    steps = math.ceil(per_rank_batches / accumulation) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * steps), steps)
    # Early stopping tracked by Loss
    start_epoch, best_loss, stale = 0, float("inf"), 0
    # Resume Logic
    if args.resume:
        resumed = load_checkpoint(args.resume, model, optimizer, scheduler, accelerator.scaler)
        if resumed["config"] != config:
            raise ValueError("Resume configuration differs")
        start_epoch, best_loss, stale = resumed["epoch"] + 1, resumed["best_loss"], resumed["patience_counter"]
        torch.set_rng_state(resumed["torch_rng"])
        torch.cuda.set_rng_state_all(resumed["cuda_rng"])
    if world > 1:
        prepare_distributed_model(model)
    model, optimizer = accelerator.prepare(model, optimizer)
    loaders = {s: accelerator.prepare(loader) for s, loader in loaders.items()}
    updates = 0
    started = time.monotonic()
    if accelerator.is_main_process:
        save_json(run / "state.json", {"status": "RUNNING", "phase": "training", "pid": os.getpid(), "world_size": world,
                                      "evidence_format": args.evidence_format, "epoch": start_epoch + 1, "updates": 0})
        print(json.dumps({"phase": "training_started", "run": str(run), "world_size": world,
                          "evidence_format": args.evidence_format, "settings": config}), flush=True)
    # Main Training Loop
    for epoch in range(start_epoch, args.epochs):
        check_space()
        model.train()
        total, count = 0.0, 0
        for step, batch in enumerate(loaders["train"]):
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    outputs = model(batch["news_input_ids"], batch["news_attention_mask"], batch["fake_path_data"], batch["real_path_data"], batch["internal_embs"])
                    loss = loss_per_sample(outputs, batch, args.aux_weight).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                # Forward-Backward pass
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                    scheduler.step()
                    updates += 1
                optimizer.zero_grad()
            # Active garbage collection to prevent memory fragmentation
            if (step + 1) % 100 == 0 and accelerator.sync_gradients:
                import gc
                gc.collect()
                torch.cuda.empty_cache()
            total += float(loss.detach()) * len(batch["ids"])
            count += len(batch["ids"])
            if accelerator.is_main_process and (step + 1) % 20 == 0:
                progress = {"status": "RUNNING", "phase": "train", "epoch": epoch + 1, "batch": step + 1,
                            "batches": len(loaders["train"]), "loss": total / count, "updates": updates,
                            "elapsed_seconds": round(time.monotonic() - started, 2)}
                save_json(run / "state.json", progress)
                print(json.dumps(progress), flush=True)
        # Validation phase
        if accelerator.is_main_process:
            save_json(run / "state.json", {"status": "RUNNING", "phase": "validation", "epoch": epoch + 1, "updates": updates})
        val, _ = evaluate(model, loaders["val"], device, args.aux_weight, accelerator)
        improved = val["loss"] < best_loss
        best_loss, stale = (val["loss"], 0) if improved else (best_loss, stale + 1)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            unwrapped = accelerator.unwrap_model(model)
            # Checkpoints are written only inside this new run.
            # Save logic for best model and checkpointing
            save_checkpoint(run / "last.pt", unwrapped, config, epoch, best_loss, stale, optimizer, scheduler, accelerator.scaler)
            if improved:
                save_checkpoint(run / "best.pt", unwrapped, config, epoch, best_loss, stale)
            event = {"epoch": epoch + 1, "val": val, "best_val_loss": best_loss, "patience_counter": stale, "updates": updates}
            with output_path(run / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")
            print(json.dumps(event), flush=True)
        accelerator.wait_for_everyone()
        if epoch + 1 >= args.min_epochs and stale >= args.patience:
            break
    # Final Testing using best model found
    load_checkpoint(run / "best.pt", accelerator.unwrap_model(model))
    # evaluate() performs distributed gathers: every rank must participate.
    if accelerator.is_main_process:
        save_json(run / "state.json", {"status": "RUNNING", "phase": "test", "epoch": epoch + 1, "updates": updates})
    test, rows = evaluate(model, loaders["test"], device, args.aux_weight, accelerator)
    if accelerator.is_main_process:
        save_json(run / "test.json", {"metrics": test, "predictions": rows, "selected_by": "validation_loss_only", "contract": runtime_contract(args.evidence_format)})
        save_json(run / "state.json", {"status": "COMPLETED", "phase": "finished", "epochs": epoch + 1,
                                      "updates": updates, "test_metrics": test, "elapsed_seconds": round(time.monotonic() - started, 2)})
    accelerator.wait_for_everyone()
    accelerator.end_training()

if __name__ == "__main__":
    train()
