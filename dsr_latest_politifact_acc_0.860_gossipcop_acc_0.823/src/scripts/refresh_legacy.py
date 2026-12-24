import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))


def active_worker(pid, run):
    if not pid or pid == os.getpid():
        return False
    path = Path("/proc") / str(pid) / "cmdline"
    if not path.exists():
        return False
    arguments = path.read_bytes().decode().split("\0")
    return str(run) in arguments and any("offline_reasoning.py" in value or "refresh_legacy.py" in value or "train.py" in value for value in arguments)


def background_worklist(manifest, available):
    result = {"dataset": manifest["dataset"], "purpose": "background_refresh_worklist", "splits": {}}
    for split, entries in manifest["splits"].items():
        selected = [item for item in entries if item["id"] not in available]
        result["splits"][split] = selected if selected else entries[:1]
    return result


def training_command(shared, epochs, min_epochs, patience, workers):
    command = [sys.executable, "-B"]
    if workers > 1:
        command.extend(("-m", "torch.distributed.run", "--standalone", "--nproc-per-node", str(workers)))
    command.extend((str(SRC / "train.py"), *shared, "--epochs", str(epochs), "--min-epochs", str(min_epochs),
                    "--patience", str(patience), "--batch-size", "1", "--effective-batch-size", "80", "--seed", "3407"))
    return command


def main():
    from arguments import add_data_arguments, configure_runtime, check_data
    parser = add_data_arguments(argparse.ArgumentParser(description="Refresh repaired legacy artifacts and optionally run approved training"))
    parser.add_argument("--device", default=os.environ.get("DSR_DEVICE", "cuda:0"))
    parser.add_argument("--devices")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--min-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    configure_runtime(args)
    if check_data(args):
        return
    from config import BASE, BKI_ROOT, DATASET_NAME, MANIFEST, PRETRAINED, RUN, SETTINGS
    from utils import bootstrap, read_json, save_json
    if SETTINGS.get("input_policy") not in ("legacy-data-repaired-v1", "legacy-data-repaired-v2"):
        raise ValueError("Prepare a separate repaired input version first")
    bootstrap()
    state_path = RUN / "state.json"
    state = read_json(state_path)
    if any(active_worker(pid, RUN) for pid in (state.get("pid"), state.get("worker_pid"), *state.get("worker_pids", []))):
        raise RuntimeError("A refresh worker for this run is already active")
    if state.get("training_started"):
        raise RuntimeError("Training has already started for this run; inspect its checkpoint and logs")
    devices = [int(value) for value in args.devices.split(",")] if args.devices else []
    if len(devices) != len(set(devices)) or any(value < 0 for value in devices):
        raise ValueError("Choose distinct nonnegative GPU indices")
    if min(args.epochs, args.min_epochs, args.patience) < 1 or args.min_epochs > args.epochs:
        raise ValueError("Invalid training epoch settings")
    shared = ["--dataset", DATASET_NAME, "--data-root", str(BASE), "--manifest", str(MANIFEST),
              "--run-dir", str(RUN), "--bki-root", str(BKI_ROOT), "--pretrained-root", str(PRETRAINED),
              "--evidence-format", "legacy"]
    manifest = read_json(MANIFEST)
    import torch
    cache_path = BKI_ROOT / "cache.pt"
    cache = torch.load(cache_path, map_location="cpu", mmap=True, weights_only=True) if cache_path.exists() else {}
    expected = {item["id"] for rows in manifest["splits"].values() for item in rows}
    if not set(cache).issubset(expected):
        raise ValueError("Cache contains news outside the selected input version")
    pending = len(expected - set(cache))
    worklist = RUN / "pending_background_manifest.json"
    if pending:
        save_json(worklist, background_worklist(manifest, set(cache)))
    cache_meta = read_json(BKI_ROOT / "manifest.json") if (BKI_ROOT / "manifest.json").exists() else {"status": "PARTIAL"}
    phases = []
    if pending:
        phases.append(("background_text", "bki-text", worklist))
    if pending or cache_meta.get("status") != "PASS":
        phases.append(("background_vectors", "bki-vectors", MANIFEST))
    phases.append(("legacy_evidence", "evidence", MANIFEST))
    state.update(status="RUNNING", pid=os.getpid(), worker_pid=None, training_started=False,
                 incremental_refresh_started=True, background_refresh_target=pending,
                 evidence_refresh_target=state.get("evidence_pending", 0),
                 started_utc=datetime.now(timezone.utc).isoformat())
    state.pop("error", None)
    active_jobs = []

    def save():
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        save_json(state_path, state)

    def wait_for_devices(selected):
        if not selected:
            return
        while True:
            result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                    check=True, capture_output=True, text=True)
            memory = {int(parts[0]): int(parts[1]) for line in result.stdout.splitlines() if (parts := line.split(","))}
            if not set(selected).issubset(memory):
                raise RuntimeError("A requested GPU is unavailable")
            if all(memory.get(device, 1000000) < 512 for device in selected):
                return
            state.update(status="WAITING_FOR_GPUS", waiting_for_phase=state["phase"])
            save()
            time.sleep(15)

    def run_workers(phase, argument, selected_manifest):
        selected_devices = devices if argument in ("bki-text", "evidence") else devices[:1] if argument == "bki-vectors" else []
        selected_devices = selected_devices or [None]
        attempts = 2 if argument in ("bki-text", "evidence") else 1
        for attempt in range(attempts):
            wait_for_devices([device for device in selected_devices if device is not None])
            jobs = []
            try:
                for shard, device in enumerate(selected_devices):
                    suffix = "_gpu" + str(device) if device is not None else ""
                    log_path = RUN / "logs" / ("refresh_" + argument + suffix + ".log")
                    log = log_path.open("a")
                    offset = log.tell()
                    log.write("\nSTART " + datetime.now(timezone.utc).isoformat() + "\n")
                    log.flush()
                    command = [sys.executable, "-B", "-u", str(SRC / "agents/offline_reasoning.py"), *shared]
                    command[command.index("--manifest") + 1] = str(selected_manifest)
                    command.extend(("--phase", argument, "--full", "--device", "cuda:0" if device is not None else args.device,
                                    "--shards", str(len(selected_devices)), "--shard", str(shard)))
                    env = dict(os.environ)
                    if device is not None:
                        env["CUDA_VISIBLE_DEVICES"] = str(device)
                    worker = subprocess.Popen(command, cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT)
                    active_jobs.append(worker)
                    jobs.append((worker, log, log_path, offset))
                state.update(status="RUNNING", phase=phase, worker_pid=jobs[0][0].pid,
                             worker_pids=[worker.pid for worker, _, _, _ in jobs],
                             logs=[str(path) for _, _, path, _ in jobs], attempt=attempt + 1)
                state.pop("waiting_for_phase", None)
                save()
                codes = [worker.wait() for worker, _, _, _ in jobs]
            finally:
                for _, log, _, _ in jobs:
                    log.close()
                active_jobs[:] = [worker for worker in active_jobs if worker.poll() is None]
            state.update(worker_pid=None, worker_pids=[])
            if not any(codes):
                return
            errors = []
            for code, (_, _, path, offset) in zip(codes, jobs):
                if code:
                    with path.open() as log:
                        log.seek(offset)
                        errors.append(log.read()[-12000:])
            if attempt + 1 == attempts or any("Traceback" in text or "out of memory" in text.lower() for text in errors):
                raise RuntimeError(phase + " failed; inspect " + ", ".join(str(path) for _, _, path, _ in jobs))

    save()
    try:
        from dataprocessing.curate_gossipcop import validate_splits
        from utils import records
        state["input_check"] = validate_splits(records())
        save()
        for phase, argument, selected_manifest in phases:
            state["phase"] = phase
            run_workers(phase, argument, selected_manifest)
            state.setdefault("completed_phases", [])
            if phase not in state["completed_phases"]:
                state["completed_phases"].append(phase)
            save()
            print(json.dumps({"phase": phase, "status": "PASS"}), flush=True)
        state.update(status="COMPLETED", phase="ready_for_training", bki_pending=0, evidence_pending=0,
                     finished_utc=datetime.now(timezone.utc).isoformat())
        worklist.unlink(missing_ok=True)
        if args.train:
            state["artifacts_completed_utc"] = state.pop("finished_utc")
            state["input_check"] = validate_splits(records())
            command = training_command(shared, args.epochs, args.min_epochs, args.patience, len(devices) or 1)
            training_arguments = command[command.index(str(SRC / "train.py")) + 1:]
            state.update(status="RUNNING", phase="training")
            wait_for_devices(devices)
            env = dict(os.environ)
            if devices:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, devices))
            log_path = RUN / "logs/train.log"
            with log_path.open("a") as log:
                subprocess.run([sys.executable, "-B", "-u", str(SRC / "train.py"), *training_arguments, "--check-only"],
                               cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                worker = subprocess.Popen(command, cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT)
                active_jobs.append(worker)
                state.update(status="RUNNING", phase="training", training_started=True,
                             worker_pid=worker.pid, training_log=str(log_path))
                save()
                while worker.poll() is None:
                    locations = sorted((RUN / "training").glob("*/state.json"), key=lambda path: path.stat().st_mtime)
                    if locations and state.get("training_run_dir") != str(locations[-1].parent):
                        state["training_run_dir"] = str(locations[-1].parent)
                        save()
                    time.sleep(2)
                if worker.returncode:
                    raise RuntimeError("Training exited " + str(worker.returncode) + "; inspect " + str(log_path))
            state.update(status="COMPLETED", phase="training_complete", worker_pid=None,
                         finished_utc=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        for worker in active_jobs:
            if worker.poll() is None:
                worker.send_signal(signal.SIGINT)
                try:
                    worker.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    pass
        state.update(status="STOPPED" if isinstance(exc, KeyboardInterrupt) else "FAILED", error=repr(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
