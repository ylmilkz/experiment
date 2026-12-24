import json
import re
import time

from config import BASE, FROZEN_FAKEDDIT, SETTINGS, resolve_image_path
from utils import save_json

MAX_IMAGES = 5
MAX_POSTS = 40
MAX_PATH_LEN = 5
POSTS_PRE_TRUNCATE = 500


def legacy_prompt(agent_type):
    from agents.prompts import FAKE_AGENT_CRITERIA, REAL_AGENT_CRITERIA
    role, goal, criteria = {
        "fake": ("Debunker", "FAKE", FAKE_AGENT_CRITERIA),
        "real": ("Verifier", "REAL", REAL_AGENT_CRITERIA),
    }[agent_type]
    output = """
Strictly output a JSON object with the following format.
Do NOT output any markdown backticks, explanation or thinking process. Just the raw JSON string.
Target JSON Format:
{"paths": [["post_12345", "post_67890"], ["image_0"], ["post_11111", "image_1"]]}
"""
    return (
        f"You are a **{role} Agent** in a multimodal fake news detection system.\n"
        "Your goal is to find evidence that the claim presented in the news report "
        f"(Title, Text, and Images) is **{goal}**.\n\n"
        "Review the Multimedia Context and Social Discussion Nodes provided above.\n"
        'Select 3 to 5 distinct "evidence paths" that best support the hypothesis '
        f"that the news is {goal.lower()}.\n"
        "Return at least one path whenever any candidate node is available; never return an empty paths list in that case.\n\n**Selection Criteria:**\n{criteria}\n{output}"
    )


class LegacyReasoner:
    def __init__(self, vlm):
        self.vlm = vlm
        self.img_idx_map = {}

    def build_context(self, record):
        posts = record.get("posts", [])
        if not SETTINGS.get("legacy_full_text"):
            posts = posts[:POSTS_PRE_TRUNCATE]
        image_candidates = record.get("images", [])
        if SETTINGS.get("input_policy") in ("legacy-repaired-v1", "legacy-data-repaired-v1", "legacy-data-repaired-v2"):
            from dataprocessing.input_quality import usable_images
            image_candidates = usable_images(record)
        images = sorted(image_candidates, key=lambda x: x.get("clip_score", 0), reverse=True)[:MAX_IMAGES]
        selected = sorted(posts, key=lambda x: x.get("pagerank_score", 0), reverse=True)[:MAX_POSTS]
        image_paths = []
        self.img_idx_map = {}
        text = "【Context Information】\n"
        for index, image in enumerate(images):
            path = resolve_image_path(image["path"])
            if path.is_file():
                image_paths.append(str(path))
                self.img_idx_map[index] = image["path"]
                text += f"[Node: image_{index}] (PR: {image.get('pagerank_score', 0):.4f}, CLIP: {image.get('clip_score', 0):.2f})\n"
        body = record.get("text", "")
        body = body if SETTINGS.get("legacy_full_text") else body[:1000]
        text += f"\nTitle: {record.get('title', '')}\nContent: {body}\n\nSocial Nodes:\n"
        for post in selected:
            trust = post.get("user_profile", {}).get("history_trust_score", 0.5)
            post_text = post.get("text", "")
            post_text = post_text if SETTINGS.get("legacy_full_text") else post_text[:100]
            text += f"- [Node: post_{post['id']}] (PR: {post.get('pagerank_score', 0):.3f}, Trust: {trust:.2f}) \"{post_text}\"\n"
        if not SETTINGS.get("legacy_full_text") and len(text) > 12000:
            text = text[:12000] + "..."
        return image_paths, text

    def compact_retry_prompt(self, record, agent_type):
        selected = sorted(record.get("posts", []), key=lambda x: x.get("pagerank_score", 0), reverse=True)[:MAX_POSTS if SETTINGS.get("legacy_full_text") else 12]
        aliases = {}
        candidates = []
        for index, post in enumerate(selected):
            alias = "post_" + str(index)
            aliases[alias] = "post_" + str(post["id"])
            post_text = str(post.get("text", ""))
            candidates.append(alias + ": " + (post_text if SETTINGS.get("legacy_full_text") else post_text[:100]))
        candidates.extend("image_" + str(index) for index in sorted(self.img_idx_map))
        title = str(record.get("title", ""))
        body = str(record.get("text", ""))
        if not SETTINGS.get("legacy_full_text"):
            title, body = title[:500], body[:600]
        hypothesis = "FAKE" if agent_type == "fake" else "REAL"
        prompt = "\n".join([
            "Return exactly one JSON object and nothing else.",
            "The hypothesis is that the news is " + hypothesis + ".",
            "Choose up to five evidence paths from the exact short candidate IDs below.",
            "Every node string must match a candidate character-for-character.",
            "Use post_0, post_1 and so on instead of any long numeric post ID.",
            "Do not repeat digits, invent IDs, or output markdown.",
            "Return at least one path whenever any candidate node is listed; do not return an empty paths list.",
            "Title: " + title,
            "Content: " + body,
            "Candidates: " + ", ".join(candidates),
            'Format: {"paths": [["post_0"], ["image_0"]]}'
        ])
        return prompt, aliases

    def expand_retry_nodes(self, output, aliases):
        expanded = []
        for path in output:
            if isinstance(path, list):
                expanded.append([aliases.get(str(node), str(node)) for node in path])
            else:
                expanded.append(aliases.get(str(path), str(path)))
        return expanded


    def reconstruct_paths(self, output, record):
        lookup = {str(post["id"]): post for post in record.get("posts", [])}
        items = []
        if isinstance(output, list):
            for item in output:
                items.append(str(item[-1]) if isinstance(item, list) and item else str(item))
        paths = []
        for node in items:
            if "image_" in node:
                match = re.search(r"image_(\d+)", node)
                if match and int(match.group(1)) in self.img_idx_map:
                    paths.append([record["id"], self.img_idx_map[int(match.group(1))]])
            elif node.startswith("post_") or node in lookup:
                current = node[5:].strip() if node.startswith("post_") else node
                chain = []
                while current and current != "SOURCE" and len(chain) < 15:
                    if current in chain or current not in lookup:
                        break
                    chain.append(current)
                    parent = str(lookup[current].get("parent_id", "SOURCE"))
                    if parent == current:
                        break
                    current = parent
                chain.reverse()
                if chain:
                    paths.append([record["id"]] + chain[-(MAX_PATH_LEN - 1):])
        return paths

    def parse_paths_response(self, text):
        text = str(text or "").strip()
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", text):
            try:
                value, _ = decoder.raw_decode(text[match.start():])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and isinstance(value.get("paths"), list):
                return value["paths"]
        marker = re.search(r'"paths"\s*:\s*\[', text)
        if marker:
            fragment = text[marker.end():]
            paths = []
            for item in re.finditer(r'\[\s*"', fragment):
                try:
                    value, _ = decoder.raw_decode(fragment[item.start():])
                except json.JSONDecodeError:
                    continue
                if isinstance(value, list) and value and all(isinstance(x, str) for x in value):
                    paths.append(value)
            if paths:
                return paths[:int(SETTINGS.get("beam_width", 5))]
        raise ValueError("Legacy agent did not return paths JSON")

    def run_inference(self, record, agent_type):
        images, context = self.build_context(record)
        if not record.get("posts") and self.img_idx_map:
            index = min(self.img_idx_map)
            prompt = context + "\nReturn exactly one JSON object with paths containing the only candidate image_" + str(index) + ": {\"paths\": [[\"image_" + str(index) + "\"]]}. Do not return an empty paths list.\n"
        else:
            prompt = context + "\n" + legacy_prompt(agent_type)
        last_error = None
        attempts = 1 + max(0, int(SETTINGS.get("request_retries", 1)))
        for attempt in range(attempts):
            aliases = {}
            if attempt == 0:
                attempt_prompt = prompt
            else:
                attempt_prompt, aliases = self.compact_retry_prompt(record, agent_type)
            try:
                if SETTINGS.get("legacy_full_text"):
                    from agents.context_budget import generate_with_body_budget
                    text, _ = generate_with_body_budget(self.vlm, images, attempt_prompt, 400 if attempt == 0 else 192, record.get("text", ""))
                else:
                    text = self.vlm.generate(images, attempt_prompt, 400 if attempt == 0 else 192)
                output = self.parse_paths_response(text)
                if aliases:
                    output = self.expand_retry_nodes(output, aliases)
                if SETTINGS.get("legacy_full_text"):
                    self.last_body_context = dict(self.vlm.last_body_context)
                paths = self.reconstruct_paths(output, record)
                if not paths:
                    raise ValueError("Legacy agent returned no valid evidence paths")
                return paths
            except ValueError as exc:
                last_error = exc
        raise ValueError(str(last_error) if last_error else "Legacy agent did not return paths JSON")



def connect_missing_roots(record):
    root = "news:" + record["id"]
    aliases = {record["id"]: root}
    aliases.update({post["id"]: "post:" + post["id"] for post in record.get("posts", [])})
    aliases.update({image["path"]: "image:" + image["path"] for image in record.get("images", [])})
    edges = record["graph"]["edges"]
    pairs = {(edge["source"], edge["target"]) for edge in edges}
    added = 0
    for direction in ("fake", "real"):
        for path in record["evidence_subset"][direction + "_agent_paths"]:
            first = aliases[path[1]]
            if (root, first) not in pairs:
                edges.append({"source": root, "target": first, "type": "mention_by"})
                pairs.add((root, first))
                added += 1
    return added


def generate_legacy_evidence(reasoner, items):
    from dataset_loader import legacy_paths
    if FROZEN_FAKEDDIT:
        raise ValueError("Keep historical Fakeddit inputs unchanged; prepare a separate input directory first")
    done = failed = 0
    for _, item, record in items:
        metadata = record.get("preprocessing", {})
        if metadata.get("legacy_input_format") != "legacy-v1":
            raise ValueError("Run prepare_legacy.py before generating legacy evidence")
        policy = SETTINGS.get("input_policy")
        subset = record.get("evidence_subset") or {}
        has_both_paths = bool(subset.get("fake_agent_paths")) and bool(subset.get("real_agent_paths"))
        if metadata.get("evidence_paths_generated") and has_both_paths and (policy is None or metadata.get("evidence_input_policy") == policy):
            done += 1
            print(json.dumps({"phase": "legacy_evidence", "id": record["id"], "resumed": True}), flush=True)
            continue
        started = time.monotonic()
        try:
            paths, contexts = {}, {}
            for direction in ("fake", "real"):
                paths[direction + "_agent_paths"] = reasoner.run_inference(record, direction)
                if SETTINGS.get("legacy_full_text"):
                    contexts[direction] = reasoner.last_body_context
            record["evidence_subset"] = paths
            added = connect_missing_roots(record)
            legacy_paths(record)
            metadata.update(evidence_paths_generated=True, evidence_method="legacy_node_selection_parent_backtrace")
            if policy is not None:
                metadata["evidence_input_policy"] = policy
            if policy in ("legacy-data-repaired-v1", "legacy-data-repaired-v2"):
                metadata["evidence_origin"] = "regenerated_for_corrected_input"
            if contexts:
                metadata["evidence_body_context"] = contexts
            save_json(BASE / item["path"], record)
            done += 1
            print(json.dumps({"phase": "legacy_evidence", "id": record["id"], "status": "PASS",
                              "fake_paths": len(paths["fake_agent_paths"]), "real_paths": len(paths["real_agent_paths"]),
                              "added_root_edges": added, "seconds": round(time.monotonic() - started, 2)}), flush=True)
        except Exception as exc:
            failed += 1
            print(json.dumps({"phase": "legacy_evidence", "id": record["id"], "status": "FAILED",
                              "error": str(exc)[:800]}), flush=True)
            if "out of memory" in str(exc).lower():
                raise
    return {"status": "PASS" if not failed else "FAILED", "completed": done, "failed": failed}

