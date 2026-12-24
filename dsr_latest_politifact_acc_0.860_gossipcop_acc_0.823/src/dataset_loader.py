import math
import os
import sys
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset
from PIL import Image
# --- Dynamic Path Configuration ---
# Add project root to sys.path to ensure 'config' can be imported
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from config import BKI_ROOT, MANIFEST, RUN, SRC, MILKZ, BASE, SETTINGS, NODE_TYPES, EDGE_TYPES, FROZEN_FAKEDDIT_CLASS_SIZE, edge_types_for, DATASET_NAME, resolve_image_path
from utils import records, read_json, graph_path, evidence_path, stable_hash, file_hash
from dataprocessing.graphs import validate_graph, validate_path

# --- Global Configurations ---
MAX_PATHS = SETTINGS["beam_width"]
MAX_PATH_LEN = SETTINGS["max_nodes"]
MAX_TEXT_LEN = SETTINGS["news_text_tokens"]
USER_FEAT_DIM = 8

# Global singletons to prevent reloading models in collate_fn
_TOKENIZER = None
_PROCESSOR = None
_CACHE = {}

def get_tokenizer():
    return processors()[0]

def get_clip_processor():
    return processors()[1]

def processors():
    global _TOKENIZER, _PROCESSOR
    from transformers import AutoTokenizer, CLIPProcessor
    from config import PRETRAINED
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(PRETRAINED / "roberta-base", local_files_only=True)
        _PROCESSOR = CLIPProcessor.from_pretrained(PRETRAINED / "clip-vit-base-patch32", local_files_only=True)
    return _TOKENIZER, _PROCESSOR

def profile_features(profile):
    """Map user metadata to four values and four explicit missingness indicators."""
    values, missing = [], []
    absent = set(profile.get("missing_fields") or [])
    for key in ("followers_count", "friends_count", "verified", "history_trust_score"):
        v = profile.get(key)
        known = v is not None and key not in absent
        if key == "history_trust_score" and profile.get("trust_source") != "measured":
            known = False
        if key == "verified":
            val = float(bool(v)) if known else 0.0
        elif key in ("followers_count", "friends_count"):
            val = math.log1p(max(float(v), 0)) / 10 if known else 0.0
        else:
            val = float(v) if known else 0.0
        if not math.isfinite(val):
            raise ValueError("Nonfinite profile feature")
        values.append(val)
        missing.append(float(not known))
    return values + missing

def _legacy_profile_payload(profile):
    profile = dict(profile or {})
    profile.pop("author", None)
    return profile

# def split_balanced_holdout(dataset, seed=3407):
#     groups = {"real": [], "fake": []}
#     seen = set()
#     for index, path in enumerate(dataset.file_paths):
#         with open(path, "r", encoding="utf-8") as f:
#             record = json.load(f)

#         news_id = record["id"]
#         label = record["label"]

#         if label not in groups:
#             raise ValueError(f"Unexpected label: {label}")
#         if not news_id or news_id in seen:
#             raise ValueError(f"Missing or duplicate news ID: {news_id}")

#         seen.add(news_id)
#         groups[label].append((news_id, index))

#     val_indices = []
#     test_indices = []

#     for label, rows in groups.items():
#         if len(rows) != 6338:
#             raise ValueError(
#                 f"{label}: expected 6338 samples, got {len(rows)}"
#             )

#         rows.sort(key=lambda item: (
#             hashlib.sha256(
#                 f"{seed}:valtest:{item[0]}".encode("utf-8")
#             ).hexdigest(),
#             item[0],
#         ))

#         half = len(rows) // 2
#         val_indices.extend(index for _, index in rows[:half])
#         test_indices.extend(index for _, index in rows[half:])

#     return Subset(dataset, val_indices), Subset(dataset, test_indices)

def split_balanced_holdout(dataset, seed=3407, expected_per_class=FROZEN_FAKEDDIT_CLASS_SIZE):
    if seed != SETTINGS["seed"] or expected_per_class != FROZEN_FAKEDDIT_CLASS_SIZE:
        raise ValueError("Use the frozen seed and class counts")
    val = DialectiGraphDataset(split="val", bki_required=dataset.bki_required)
    test = DialectiGraphDataset(split="test", bki_required=dataset.bki_required)
    return val, test


def legacy_paths(record):
    graph = record["graph"]
    node_ids = graph["nodes"]
    if not isinstance(node_ids, list) or any(not isinstance(nid, str) for nid in node_ids):
        raise ValueError("Legacy graph requires a list of typed node IDs")
    available = set(node_ids)
    nodes, aliases = {}, {}
    vocabulary = edge_types_for("legacy")

    def register(raw_id, node_id, payload):
        if not isinstance(raw_id, str) or not raw_id:
            raise ValueError("Invalid legacy node ID")
        if node_id in nodes and nodes[node_id] != payload:
            raise ValueError("Conflicting legacy node metadata: " + node_id)
        nodes[node_id] = payload
        for alias in (raw_id, node_id):
            if alias in aliases and aliases[alias] != node_id:
                raise ValueError("Ambiguous legacy node ID: " + alias)
            aliases[alias] = node_id

    root = "news:" + record["id"]
    text = "\n".join(value for value in (record.get("title", ""), record.get("text", "")) if value)
    register(record["id"], root, {"type": "news", "text": text})
    for post in record.get("posts", []):
        register(post["id"], "post:" + post["id"], {"type": "post", "text": post.get("text", "")})
        profile = _legacy_profile_payload(post.get("user_profile", {}))
        uid = profile.get("id")
        if uid:
            register(uid, "user:" + uid, {"type": "user", "profile": profile})
    for image in record.get("images", []):
        register(image["path"], "image:" + image["path"], {"type": "image", "path": image["path"]})
    edges = {}
    for edge in graph["edges"]:
        if edge["source"] not in available or edge["target"] not in available:
            raise ValueError("Legacy edge refers to an absent node")
        if edge["type"] not in vocabulary or edge["type"] in ("PAD", "ROOT"):
            raise ValueError("Unknown legacy relation: " + edge["type"])
        edges.setdefault((edge["source"], edge["target"]), set()).add(edge["type"])
    excluded = set()
    if SETTINGS.get("input_policy") in ("legacy-repaired-v1", "legacy-data-repaired-v1", "legacy-data-repaired-v2"):
        from dataprocessing.input_quality import usable_images
        allowed = {image["path"] for image in usable_images(record)}
        excluded = {image["path"] for image in record.get("images", [])} - allowed
    result = {}
    for direction in ("fake", "real"):
        paths = record["evidence_subset"][direction + "_agent_paths"]
        if not isinstance(paths, list):
            raise ValueError("Invalid legacy path container")
        result[direction] = []
        for path in paths[:SETTINGS["beam_width"]]:
            if any(n in excluded for n in path):
                continue
            if not isinstance(path, list) or not 2 <= len(path) <= SETTINGS["max_nodes"]:
                raise ValueError("Invalid legacy path length")
            canonical = []
            for raw_id in path:
                if not isinstance(raw_id, str) or raw_id not in aliases:
                    raise ValueError("Unresolved legacy path node: " + str(raw_id))
                nid = aliases[raw_id]
                if nid not in available:
                    raise ValueError("Legacy path node is absent from the graph: " + nid)
                canonical.append(nid)
            if canonical[0] != root:
                raise ValueError("Legacy path must start at its news root")
            resolved = []
            for index, nid in enumerate(canonical):
                incoming = "ROOT"
                if index:
                    relations = edges.get((canonical[index - 1], nid), set())
                    if len(relations) != 1:
                        raise ValueError("Missing or ambiguous legacy path edge: " + canonical[index - 1] + " -> " + nid)
                    incoming = next(iter(relations))
                resolved.append(dict(nodes[nid], node_id=nid, incoming_type=incoming, position=index))
            result[direction].append(resolved)
    return result


def pack_text_chunks(tokenizer, texts, chunk_tokens=512):
    capacity = chunk_tokens - tokenizer.num_special_tokens_to_add(pair=False)
    if capacity < 1:
        raise ValueError("Chunk must hold at least one content token")
    unique, mapping, entries = {}, [], []
    for text in texts:
        if text not in unique:
            owner = len(unique)
            unique[text] = owner
            encoded = tokenizer(text, add_special_tokens=True, truncation=True, max_length=chunk_tokens,
                                stride=0, return_overflowing_tokens=True, return_special_tokens_mask=True)
            for ids, special in zip(encoded["input_ids"], encoded["special_tokens_mask"]):
                entries.append({"owner": owner, "input_ids": ids,
                                "content_mask": [1 - x for x in special]})
        mapping.append(unique[text])
    return {"entries": entries, "mapping": mapping, "unique_count": len(unique),
            "pad_token_id": tokenizer.pad_token_id}

class DialectiGraphDataset(Dataset):
    def __init__(self, data_root=None, split="train", limit=0, dataset_filter=None, bki_required=True, evidence_format="sidecar"):
        """
        Args:
            data_root: Root directory for unified_json.
            split: 'train', 'val', or 'test' from the frozen manifest.
            dataset_filter: 'all' or 'fakeddit' for the current experiment.
        """
        if data_root is not None and Path(data_root).resolve() != BASE:
            raise ValueError("data-root differs from the configured dataset root")
        # 2. Apply dataset filtering
        # "all" selects only this frozen Fakeddit experiment
        if dataset_filter not in (None, "all", DATASET_NAME):
            raise ValueError("Dataset filter differs from --dataset")
        # 1. Read the frozen sample manifest
        # Preserve the frozen sample counts without oversampling
        self.rows = [(sp, item, r) for sp, item, r in records(split, limit)]
        self.file_paths = [str(BASE / item["path"]) for _, item, _ in self.rows]
        self.evidence_format = evidence_format
        self.edge_types = edge_types_for(evidence_format)
        self.bki_required = bki_required
        self.cache = {}
        # 3. Load Internal Knowledge Cache
        if bki_required:
            p = BKI_ROOT / "cache.pt"
            meta = read_json(BKI_ROOT / "manifest.json")
            key = (str(p), p.stat().st_mtime_ns, p.stat().st_size)
            if key not in _CACHE:
                if meta["cache_sha256"] != file_hash(p):
                    raise ValueError("BKI cache hash differs")
                _CACHE[key] = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
            self.cache = _CACHE[key]
            if any(item["id"] not in self.cache for _, item, _ in self.rows):
                raise ValueError("BKI required but selected IDs are missing")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        _, item, record = self.rows[index]
        sid = item["id"]
        if self.evidence_format == "legacy":
            if SETTINGS.get("input_policy") in ("legacy-data-repaired-v1", "legacy-data-repaired-v2"):
                metadata = record.get("preprocessing", {})
                if not metadata.get("evidence_paths_generated") or metadata.get("evidence_input_policy") != SETTINGS["input_policy"]:
                    raise ValueError("Legacy evidence requires refresh for repaired input: " + sid)
            processed = legacy_paths(record)
        else:
            graph = read_json(graph_path(sid))
            validate_graph(graph)
            source = {"id": sid, "title": record.get("title"), "text": record.get("text"), "posts": record.get("posts", []), "images": record.get("images", [])}
            if graph["input_sha256"] != stable_hash(source):
                raise ValueError("Graph source differs: " + sid)
            # Evidence routing: use validated graph-sidecar paths
            evidence = read_json(evidence_path(sid))
            if evidence.get("status") != "PASS" or evidence["graph_sha256"] != graph["sha256"]:
                raise ValueError("Missing, failed, or stale evidence: " + sid)
            edge_lookup = {e["id"]: e for e in graph["edges"]}
            processed = {}
            # 2. Logic to match content
            for direction in ("fake", "real"):
                paths = evidence[direction]["paths"]
                if len(paths) > SETTINGS["beam_width"]:
                    raise ValueError("Excess paths")
                processed[direction] = []
                for path in paths:
                    validate_path(graph, path)
                    ns = []
                    for i, nid in enumerate(path["node_ids"]):
                        # 1. Resolve typed graph IDs without stripping prefixes
                        node = dict(graph["nodes"][nid], node_id=nid)
                        node["incoming_type"] = "ROOT" if i == 0 else edge_lookup[path["edge_ids"][i - 1]]["type"]
                        node["position"] = i
                        ns.append(node)
                    processed[direction].append(ns)
        # Exact news IDs for internal knowledge lookup
        vec = self.cache[sid] if self.bki_required else torch.zeros(3584)
        if vec.shape != (3584,) or not torch.isfinite(vec).all() or (self.bki_required and vec.norm() <= 0):
            raise ValueError("Invalid BKI vector")
        return {"id": sid, "title": record.get("title", ""), "label": 1 if item["label"] == "fake" else 0, "internal_emb": vec,
                "fake": processed["fake"], "real": processed["real"], "edge_types": self.edge_types}

    @staticmethod
    def collate_fn(batch):
        # Warm up processors
        tokenizer, processor = processors()
        vocabulary = batch[0].get("edge_types", EDGE_TYPES)
        if any(sample.get("edge_types", EDGE_TYPES) != vocabulary for sample in batch):
            raise ValueError("Mixed evidence vocabularies in a batch")
        b, k, l = len(batch), SETTINGS["beam_width"], SETTINGS["max_nodes"]

        def pack(direction):
            node_mask = torch.zeros(b, k, l, dtype=torch.bool)
            types = torch.zeros(b, k, l, dtype=torch.long)
            edge_types = torch.zeros_like(types)
            positions = torch.zeros_like(types)
            users = torch.zeros(b, k, l, 8)
            texts, images, ti, ii, ui = [], [], [], [], []
            path_ids = []
            for bi, sample in enumerate(batch):
                sample_ids = []
                for pi, path in enumerate(sample[direction]):
                    sample_ids.append([n["node_id"] for n in path])
                    for ni, node in enumerate(path):
                        node_mask[bi, pi, ni] = True
                        types[bi, pi, ni] = NODE_TYPES[node["type"]]
                        edge_types[bi, pi, ni] = vocabulary[node["incoming_type"]]
                        positions[bi, pi, ni] = ni
                        # It's the News root
                        # It's a social post
                        if node["type"] in ("news", "post", "topic"):
                            ti.append((bi, pi, ni, len(texts)))
                            # Pad with empty string
                            texts.append(node.get("text", ""))
                        elif node["type"] == "image":
                            # Image path
                            path_on_disk = resolve_image_path(node["path"])
                            if not path_on_disk.is_relative_to(MILKZ):
                                raise ValueError("Image outside milkz")
                            with Image.open(path_on_disk) as image:
                                images.append(image.convert("RGB").copy())
                            ii.append((bi, pi, ni, len(images) - 1))
                        # Handle unknown/user nodes
                        elif node["type"] == "user":
                            users[bi, pi, ni] = torch.tensor(profile_features(node.get("profile", {})))
                            ui.append((bi, pi, ni))
                path_ids.append(sample_ids)
            chunked = SETTINGS.get("text_encoding") == "chunked"
            chunks = pack_text_chunks(tokenizer, texts, SETTINGS["text_chunk_tokens"]) if texts and chunked else None
            return {"text_chunks": chunks, "mask": node_mask, "path_mask": node_mask.any(-1), "node_type_ids": types, "edge_type_ids": edge_types,
                    "position_ids": positions, "user_tensor": users, "text_indices": ti, "img_indices": ii, "user_indices": ui,
                    "text_inputs": tokenizer(texts, padding=True, truncation=True, max_length=SETTINGS["node_text_tokens"], return_tensors="pt") if texts and not chunked else None,
                    "image_inputs": processor(images=images, return_tensors="pt") if images else None, "path_ids": path_ids}

        news = tokenizer([x["title"] for x in batch], padding=True, truncation=True, max_length=SETTINGS["news_text_tokens"], return_tensors="pt")
        return {"ids": [x["id"] for x in batch], "labels": torch.tensor([x["label"] for x in batch]),
                "news_input_ids": news.input_ids, "news_attention_mask": news.attention_mask,
                "internal_embs": torch.stack([x["internal_emb"] for x in batch]),
                "fake_path_data": pack("fake"), "real_path_data": pack("real")}

