import os
import torch
from pathlib import Path
from config import RUN, SETTINGS, NODE_TYPES, edge_types_for, DATASET_NAME, IMAGE_ROOT, BASE
from utils import output_path

def runtime_contract(evidence_format="sidecar"):
    from models.dialectic import ARCHITECTURE
    vocabulary = edge_types_for(evidence_format)
    architecture = ARCHITECTURE if evidence_format == "sidecar" else dict(ARCHITECTURE, evidence_format=evidence_format, edge_types=vocabulary)
    contract = {"architecture": architecture, "version": SETTINGS["version"], "settings": SETTINGS,
                "node_types": NODE_TYPES, "edge_types": vocabulary, "dataset": DATASET_NAME,
                "data_root": str(BASE), "image_root": str(IMAGE_ROOT) if IMAGE_ROOT else None}
    if evidence_format == "legacy":
        contract.update(evidence_format="legacy", path_selection={"order": "stored", "per_side": SETTINGS["beam_width"], "max_nodes": SETTINGS["max_nodes"]})
    return contract

def trainable_state(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    state = {n: v.detach().cpu().contiguous() for n, v in model.state_dict().items() if n in names}
    if set(state) != names:
        raise ValueError("Incomplete trainable checkpoint")
    return state

def restore_trainable(model, state):
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        raise ValueError("Checkpoint trainable parameter names differ")
    for name, p in model.named_parameters():
        if name in expected and (state[name].shape != p.shape or not torch.isfinite(state[name]).all()):
            raise ValueError("Invalid checkpoint tensor: " + name)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or expected.intersection(missing):
        raise ValueError("Checkpoint load mismatch")

def save_checkpoint(path, model, config, epoch, best_loss, patience_counter, optimizer=None, scheduler=None, scaler=None, purpose="training"):
    target = output_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    contract = runtime_contract(getattr(model, "evidence_format", "sidecar"))
    if getattr(model, "architecture", contract["architecture"]) != contract["architecture"]:
        raise ValueError("Model architecture differs from checkpoint contract")
    value = {"schema": "dsr-trainable-v1", "purpose": purpose, "contract": contract, "config": config,
             "epoch": epoch, "best_loss": best_loss, "patience_counter": patience_counter, "trainable": trainable_state(model),
             "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}
    if optimizer is not None:
        value["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        value["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        value["scaler"] = scaler.state_dict()
    temp = output_path(target.with_name(target.name + "." + str(os.getpid()) + ".tmp"))
    torch.save(value, temp)
    os.replace(temp, target)

def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None):
    path = Path(path).resolve()
    if not path.is_relative_to(RUN):
        raise ValueError("Use only checkpoints from this artifact run")
    value = torch.load(path, map_location="cpu", weights_only=True)
    current_contract = runtime_contract(getattr(model, "evidence_format", "sidecar"))
    stored_contract = value.get("contract", {})
    if value.get("schema") != "dsr-trainable-v1" or stored_contract.get("architecture") != current_contract["architecture"]:
        raise ValueError("Old architecture or stale artifact checkpoint cannot be loaded")
    if optimizer is not None and value.get("purpose") != "training":
        raise ValueError("Inference-only checkpoints cannot resume training")
    restore_trainable(model, value["trainable"])
    if optimizer is not None:
        optimizer.load_state_dict(value["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(value["scheduler"])
    if scaler is not None and value.get("scaler") is not None:
        scaler.load_state_dict(value["scaler"])
    return value
