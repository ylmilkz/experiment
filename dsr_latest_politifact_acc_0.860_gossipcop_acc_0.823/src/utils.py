import os
import sys
import json
import hashlib
import shutil
import tempfile
import time
from pathlib import Path

from config import MILKZ, RUN, SETTINGS, PRETRAINED, resolve_image_path
def output_path(path):
    p = Path(path).resolve()
    if not p.is_relative_to(MILKZ) or p == MILKZ:
        raise ValueError("Write target outside milkz")
    return p

def bootstrap():
    sys.dont_write_bytecode = True
    for name, rel in {
        "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp", "HF_HOME": "cache/hf",
        "HF_HUB_CACHE": "cache/hf/hub", "TORCH_HOME": "cache/torch",
        "TRITON_CACHE_DIR": "cache/triton", "CUDA_CACHE_PATH": "cache/cuda",
        "XDG_CACHE_HOME": "cache", "TORCHINDUCTOR_CACHE_DIR": "cache/inductor",
        "SCREENDIR": "screen"
    }.items():
        p = output_path(RUN / rel)
        p.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(p)
    for name in ("logs", "graphs", "evidence", "bki/text", "bki/vectors", "topics"):
        output_path(RUN / name).mkdir(parents=True, exist_ok=True)
    os.chmod(RUN / "screen", 0o700)
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "PYTHONDONTWRITEBYTECODE"):
        os.environ[key] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "2"
    tempfile.tempdir = str(RUN / "tmp")

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def save_json(path, value):
    p = output_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + "." + str(os.getpid()) + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, p)

def check_space():
    free = shutil.disk_usage(RUN).free / 1024**3
    if free < SETTINGS["minimum_free_gib"]:
        raise RuntimeError("Less than five GiB free; stopping without deleting data")
    return free

def records(split=None, limit=0, shard=0, shards=1):
    if shards < 1 or not 0 <= shard < shards:
        raise ValueError("Invalid shard")
    from data_catalog import dataset_manifest, read_record
    m = dataset_manifest()
    split = "val" if split == "validation" else split
    if split is not None and split not in m["splits"]:
        raise ValueError("Unknown split: " + str(split))
    rows = [(sp, r) for sp, rs in m["splits"].items() for r in rs if split is None or sp == split]
    rows.sort(key=lambda x: x[1]["id"])
    if limit:
        rows = rows[:limit]
    for sp, item in rows:
        if int(hashlib.sha256(item["id"].encode()).hexdigest(), 16) % shards != shard:
            continue
        r = read_record(item)
        yield sp, item, r

def graph_path(sid):
    return RUN / "graphs" / (sid + ".json")

def evidence_path(sid):
    return RUN / "evidence" / (sid + ".json")

def background_input(record):
    images = []
    selected_images = record.get("images", [])
    if SETTINGS.get("input_policy") in ("legacy-repaired-v1", "legacy-data-repaired-v1", "legacy-data-repaired-v2"):
        from dataprocessing.input_quality import usable_images
        selected_images = usable_images(record)
        if SETTINGS["input_policy"] == "legacy-repaired-v1":
            selected_images = sorted(selected_images, key=lambda image: image.get("clip_score", 0), reverse=True)
    for image in selected_images:
        p = resolve_image_path(image["path"])
        if not p.is_relative_to(MILKZ) or not p.is_file():
            raise ValueError("Image unavailable or outside milkz: " + str(p))
        images.append({"path": str(p), "sha256": file_hash(p)})
    return {"id": record["id"], "title": record.get("title", ""), "body": record.get("text", ""), "images": images}

def background_signature(inp, model):
    from agents.prompts import BKI_PROMPT
    prompt = BKI_PROMPT
    if SETTINGS.get("input_policy") == "legacy-data-repaired-v2":
        from agents.background import CONTEXT_TASK
        prompt = CONTEXT_TASK
    value = stable_hash({"input": inp, "model": model, "prompt": prompt, "sampling": "greedy", "max_tokens": SETTINGS["background_max_tokens"]})
    if SETTINGS.get("input_policy") in ("legacy-repaired-v1", "legacy-data-repaired-v2"):
        value = stable_hash({"source": value, "input_policy": SETTINGS["input_policy"]})
    if SETTINGS.get("input_policy") == "legacy-data-repaired-v2":
        from agents.background import CONTEXT_SYSTEM
        value = stable_hash({"source": value, "system_prompt": CONTEXT_SYSTEM,
                             "retry_policy": SETTINGS["background_retry_policy"]})
    return value

def model_signature(name):
    p = PRETRAINED / name
    index = p / "model.safetensors.index.json"
    cfg = {x: file_hash(p / x) for x in ["config.json", "tokenizer_config.json"] if (p / x).is_file()}
    if index.exists():
        cfg["index"] = file_hash(index)
        names = sorted(set(read_json(index)["weight_map"].values()))
    else:
        names = sorted(x.name for x in p.glob("*.safetensors"))
    if not names:
        raise ValueError("No model weights: " + name)
    cfg["weight_file_metadata"] = []
    for n in names:
        st = (p / n).stat()
        cfg["weight_file_metadata"].append((n, st.st_size, st.st_mtime_ns))
    return stable_hash({"name": name, "files": cfg})

