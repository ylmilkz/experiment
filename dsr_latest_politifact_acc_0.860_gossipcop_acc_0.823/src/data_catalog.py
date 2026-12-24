import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from config import BASE, BKI_ROOT, DATASET_NAME, MANIFEST, PRETRAINED, RUN

_SPLITS = ("train", "val", "test")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _validate_record(record, expected_id=None, expected_label=None):
    sid, label = record.get("id"), record.get("label")
    if not isinstance(sid, str) or not sid:
        raise ValueError("Missing news ID")
    if label not in ("real", "fake"):
        raise ValueError("Use explicit real/fake labels, not ambiguous numeric labels: " + sid)
    if expected_id is not None and (sid != expected_id or label != expected_label):
        raise ValueError("Sample differs from its split manifest: " + sid)
    if record.get("source") != DATASET_NAME:
        raise ValueError("Sample source does not match the selected dataset: " + sid)
    if not isinstance(record.get("title"), str) or not isinstance(record.get("text", ""), str):
        raise ValueError("News title and body must be strings: " + sid)
    return sid, label


@lru_cache(maxsize=1)
def dataset_manifest():
    if not BASE.is_dir():
        raise FileNotFoundError("Data directory not found: " + str(BASE))
    if MANIFEST is not None:
        value = _read(MANIFEST)
        if not isinstance(value, dict) or not isinstance(value.get("splits"), dict):
            raise ValueError("Manifest must contain a splits object")
        selected = value.get("dataset")
        if selected is not None and selected != DATASET_NAME:
            raise ValueError("Manifest belongs to another dataset")
        splits = {}
        for name, entries in value["splits"].items():
            split = "val" if name == "validation" else name
            if split not in _SPLITS or split in splits or not isinstance(entries, list):
                raise ValueError("Invalid or duplicate manifest split: " + name)
            splits[split] = entries
    else:
        root = BASE / DATASET_NAME if (BASE / DATASET_NAME / "train").is_dir() else BASE
        splits = {}
        for split in _SPLITS:
            aliases = ("val", "validation") if split == "val" else (split,)
            dirs = [root / name for name in aliases if (root / name).is_dir()]
            if len(dirs) != 1:
                raise ValueError("Provide exactly one " + split + " directory or an explicit --manifest")
            entries = []
            for path in sorted(dirs[0].glob("*.json")):
                sid, label = _validate_record(_read(path))
                entries.append({"id": sid, "label": label, "path": path.relative_to(BASE).as_posix()})
            splits[split] = entries
    if set(splits) != set(_SPLITS) or any(not splits[s] for s in _SPLITS):
        raise ValueError("Nonempty train, val and test splits are required; no automatic resplitting is performed")
    seen, paths = set(), set()
    normalized = {}
    for split in _SPLITS:
        normalized[split] = []
        for item in splits[split]:
            if not isinstance(item, dict):
                raise ValueError("Manifest entries must be objects")
            sid, label, name = item.get("id"), item.get("label"), item.get("path")
            if not isinstance(sid, str) or not sid or label not in ("real", "fake") or not isinstance(name, str):
                raise ValueError("Invalid split entry")
            path = (BASE / name).resolve()
            if not path.is_relative_to(BASE) or not path.is_file():
                raise ValueError("Manifest file is absent or outside --data-root: " + name)
            if sid in seen or path in paths:
                raise ValueError("News ID or file appears more than once across splits: " + sid)
            seen.add(sid)
            paths.add(path)
            normalized[split].append({"id": sid, "label": label, "path": path.relative_to(BASE).as_posix()})
    return {"dataset": DATASET_NAME, "splits": normalized}


def split_sizes():
    return {split: len(rows) for split, rows in dataset_manifest()["splits"].items()}


def data_summary():
    manifest = dataset_manifest()
    return {
        "dataset": DATASET_NAME, "data_root": str(BASE),
        "manifest": str(MANIFEST) if MANIFEST else None,
        "split_source": "manifest" if MANIFEST else "existing_directories",
        "splits": {split: {"count": len(rows), "labels": dict(Counter(x["label"] for x in rows))}
                   for split, rows in manifest["splits"].items()},
        "run_dir": str(RUN), "bki_root": str(BKI_ROOT),
        "pretrained_root": str(PRETRAINED),
        "bki_cache_exists": (BKI_ROOT / "cache.pt").is_file(),
        "training_started": False,
    }


def read_record(item):
    record = _read(BASE / item["path"])
    _validate_record(record, item["id"], item["label"])
    images = record.get("images", [])
    if not isinstance(images, list):
        raise ValueError("Images must be a list: " + item["id"])
    if any(image.get("available") is False for image in images):
        record = dict(record, images=[image for image in images if image.get("available") is not False])
    return record

