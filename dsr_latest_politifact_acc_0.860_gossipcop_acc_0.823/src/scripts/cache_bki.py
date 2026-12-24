import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]

def wait_for_runtime(args):
    if not (args.wait_for_pid or args.wait_for_gpu):
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = args.output_dir / "tmp"
    temp_dir.mkdir(exist_ok=True)
    path = args.output_dir / "takeover.json"
    state = {"pid": os.getpid(), "device": args.devices[0],
             "wait_for_pid": args.wait_for_pid, "training_started": False, "evidence_started": False}
    def update(status, error=None):
        state.update(status=status, updated_utc=datetime.now(timezone.utc).isoformat())
        if error:
            state["error"] = error
        else:
            state.pop("error", None)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(path)
    if args.wait_for_pid:
        process = Path("/proc") / str(args.wait_for_pid) / "stat"
        marker = process.read_text().rsplit(") ", 1)[1].split()[19] if process.exists() else None
        update("WAITING_CURRENT_JOB")
        while process.exists() and process.read_text().rsplit(") ", 1)[1].split()[19] == marker:
            time.sleep(30)
    if args.wait_for_gpu:
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(args.devices[0]), TMPDIR=str(temp_dir),
                   PYTHONDONTWRITEBYTECODE="1")
        probe = [sys.executable, "-B", "-c", "import torch; torch.empty(1, device='cuda:0')"]
        while True:
            result = subprocess.run(probe, env=env, capture_output=True, text=True, timeout=45)
            if result.returncode == 0:
                break
            update("WAITING_GPU", result.stderr[-900:])
            time.sleep(60)
    (args.output_dir / "exit_code").unlink(missing_ok=True)
    update("STARTING")

def main():
    parser = argparse.ArgumentParser(description="Generate background text and embeddings on the selected GPUs")
    parser.add_argument("--datasets", nargs="+", required=True, choices=("politifact", "gossipcop", "fakeddit"))
    parser.add_argument("--devices", nargs="+", type=int, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wait-for-pid", type=int, default=0)
    parser.add_argument("--wait-for-gpu", action="store_true")
    args = parser.parse_args()
    wait_for_runtime(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    state = {"status": "RUNNING", "phase": "background_text", "pid": os.getpid(),
             "started_utc": datetime.now(timezone.utc).isoformat(),
             "devices": args.devices, "datasets": {}, "workers": {},
             "evidence_started": False, "training_started": False}
    runs = {name: args.runtime_root / (name + "_legacy") for name in args.datasets}
    for name, run in runs.items():
        manifest = json.loads((run / "inputs/split_manifest.json").read_text())
        state["datasets"][name] = {"target_news": sum(len(rows) for rows in manifest["splits"].values()),
                                   "run_dir": str(run)}
        (run / "logs").mkdir(parents=True, exist_ok=True)
        (run / "tmp").mkdir(parents=True, exist_ok=True)
    def save():
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        path = args.output_dir / "state.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2) + "\n")
        temp.replace(path)

    def run_phase(name, device, phase, shard=0, shards=1, attempt=1):
        run = runs[name]
        key = name + "/" + phase + "/gpu" + str(device)
        log = run / "logs" / (phase.replace("-", "_") + "_gpu" + str(device) + ".log")
        command = [sys.executable, "-B", "-u", str(SRC / "agents/offline_reasoning.py"),
                   "--dataset", name, "--data-root", str(run / "inputs"),
                   "--manifest", str(run / "inputs/split_manifest.json"), "--run-dir", str(run),
                   "--phase", phase, "--full", "--device", "cuda:0",
                   "--shard", str(shard), "--shards", str(shards)]
        env = {k: v for k, v in os.environ.items() if not k.startswith("DSR_")}
        env.update(CUDA_VISIBLE_DEVICES=str(device), TMPDIR=str(run / "tmp"), PYTHONDONTWRITEBYTECODE="1")
        with log.open("a") as output:
            output.write("\nSTART " + datetime.now(timezone.utc).isoformat() + "\n")
            output.flush()
            process = subprocess.Popen(command, cwd=SRC, env=env, stdout=output, stderr=subprocess.STDOUT)
            with lock:
                state["workers"][key] = {"pid": process.pid, "status": "RUNNING", "log": str(log), "attempt": attempt}
                save()
            code = process.wait()
        with lock:
            state["workers"][key].update(status="COMPLETED" if code == 0 else "FAILED", exit_code=code)
            state["status"] = ("RUNNING_WITH_ERRORS" if any(
                row["status"] == "FAILED" for row in state["workers"].values()) else "RUNNING")
            save()
        return code == 0

    def text_worker(rank, device):
        passed = True
        for name in args.datasets:
            for attempt in (1, 2):
                if run_phase(name, device, "bki-text", rank, len(args.devices), attempt):
                    break
            else:
                passed = False
        return passed

    save()
    if args.wait_for_pid or args.wait_for_gpu:
        path = args.output_dir / "takeover.json"
        queued = json.loads(path.read_text())
        queued.update(status="RUNNING", updated_utc=datetime.now(timezone.utc).isoformat())
        path.write_text(json.dumps(queued, indent=2) + "\n")
    try:
        with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
            tasks = [pool.submit(text_worker, rank, device) for rank, device in enumerate(args.devices)]
            text_passed = all([task.result() for task in tasks])
        if not text_passed:
            raise RuntimeError("Background text generation failed; see worker logs. Existing cache is retained.")
        with lock:
            state["phase"] = "background_vectors"
            save()
        def vector_worker(rank, device):
            return all([run_phase(name, device, "bki-vectors")
                        for index, name in enumerate(args.datasets) if index % len(args.devices) == rank])
        with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
            tasks = [pool.submit(vector_worker, rank, device) for rank, device in enumerate(args.devices)]
            vectors_passed = all([task.result() for task in tasks])
        if not vectors_passed:
            raise RuntimeError("Background vector encoding failed; see worker logs. Existing cache is retained.")
        state.update(status="COMPLETED", phase="completed")
    except Exception as exc:
        state.update(status="FAILED", error=str(exc))
        raise
    finally:
        state["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        if args.wait_for_pid or args.wait_for_gpu:
            path = args.output_dir / "takeover.json"
            queued = json.loads(path.read_text())
            queued.update(status=state["status"], updated_utc=state["finished_utc"])
            path.write_text(json.dumps(queued, indent=2) + "\n")

if __name__ == "__main__":
    main()
