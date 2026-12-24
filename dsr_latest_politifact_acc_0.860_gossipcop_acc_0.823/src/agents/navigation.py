import json
import math
import time
from config import RUN, SRC, MILKZ, SETTINGS, resolve_image_path
from utils import stable_hash, model_signature, save_json, graph_path, evidence_path, check_space, read_json
from dataprocessing.graphs import adjacency, validate_graph, validate_path
from agents.language import NAV_PROMPT, NAV_INTERFACE, json_response
from agents.prompts import get_agent_prompt

_NO_RESPONSE = object()

def menu_for(graph, adj, beam):
    options = [e for e in adj[beam["node_ids"][-1]] if e["target"] not in beam["node_ids"]]
    # Filter adjacent nodes by PageRank
    options.sort(key=lambda e: (-graph["pagerank"][e["target"]], e["target"], e["type"], e["id"]))
    unique = {}
    for edge in options:
        unique.setdefault(edge["target"], edge)
    # Bound each PageRank-ranked neighbor menu to save context
    return {e["target"]: e for e in list(unique.values())[:SETTINGS["candidate_limit"]]}

def parse_selection(text, menu, rejected=None):
    # Extract JSON from LLM output
    obj = json_response(text)
    if obj.get("decision") not in ("continue", "stop") or not isinstance(obj.get("candidates"), list):
        raise ValueError("Invalid navigation schema")
    selected = obj["candidates"]
    if obj["decision"] == "stop":
        if selected:
            raise ValueError("STOP must have no candidates")
        return []
    seen = set()
    output = []
    for index, item in enumerate(selected):
        sid = item.get("id") if isinstance(item, dict) else None
        score = item.get("score") if isinstance(item, dict) else None
        reason = item.get("reason") if isinstance(item, dict) else None
        error = None
        if not isinstance(item, dict):
            error = "not_an_object"
        elif not isinstance(sid, str) or sid not in menu:
            error = "not_in_menu"
        elif sid in seen:
            error = "duplicate_id"
        elif isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1 or not math.isfinite(score):
            error = "invalid_score"
        elif not isinstance(reason, str) or not reason.strip() or len(reason) > 800:
            error = "invalid_reason"
        if error:
            if rejected is not None:
                rejected.append({"index": index, "id": sid if isinstance(sid, str) else None, "reason": error})
            continue
        seen.add(sid)
        output.append((dict(menu[sid], navigation_reason=reason.strip()), float(score)))
    if not output:
        raise ValueError("No valid menu candidates. Allowed IDs: " + ", ".join(menu))
    if len(output) > min(SETTINGS["beam_width"], len(menu)):
        raise ValueError("Invalid selection count")
    return output

def node_summary(graph, nid):
    node = graph["nodes"][nid]
    out = {"id": nid, "type": node["type"]}
    if node["type"] in ("news", "post", "topic"):
        # Bound node summaries to avoid context overflow
        out["content"] = node.get("text", "")[:180]
    elif node["type"] == "image":
        out["content"] = "Associated image supplied with the root claim"
    else:
        out["profile"] = {k: v for k, v in node.get("profile", {}).items() if k in ("followers_count", "friends_count", "verified")}
        out["missing_fields"] = node.get("profile", {}).get("missing_fields", [])
    return out

def rank_beams(graph, beams):
    unique = {}
    for beam in beams:
        key = (tuple(beam["node_ids"]), tuple(beam["edge_ids"]))
        unique[key] = beam
    return sorted(unique.values(), key=lambda b: (
        -(sum(b["scores"]) / max(len(b["scores"]), 1)),
        -graph["pagerank"][b["node_ids"][-1]], tuple(b["node_ids"]), tuple(b["edge_ids"])
    ))[:SETTINGS["beam_width"]]

def navigator_signature(batch_size=1):
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 4:
        raise ValueError("Navigation batch size must be one to four")
    value = {"model": model_signature(SETTINGS["vlm"]), "prompt": NAV_PROMPT, "interface": NAV_INTERFACE, "settings": SETTINGS}
    if batch_size != 1:
        value["batch_size"] = batch_size
    return stable_hash(value)

def navigation_request(graph, record, hypothesis, beam, menu):
    agent_prompt = get_agent_prompt(hypothesis)
    images = []
    for img in record.get("images", []):
        # Construct path relative to project root
        p = resolve_image_path(img["path"])
        if not p.is_relative_to(MILKZ) or not p.is_file():
            raise ValueError("Missing root image")
        images.append(str(p))
    payload = {
        "hypothesis": hypothesis,
        "allowed_next_hop_ids": list(menu),
        "max_selected_nodes": min(SETTINGS["beam_width"], len(menu)),
        "current_node": node_summary(graph, beam["node_ids"][-1]),
        "root_title": record.get("title", ""),
        "available_body": record.get("text", "")[:1000],
        "path_history": [node_summary(graph, n) for n in beam["node_ids"]],
        "reasoning_notes": beam.get("reasons", []),
        "candidate_menu": [{"id": alias, "node": node_summary(graph, e["target"]), "edge_type": e["type"], "pagerank": graph["pagerank"][e["target"]]} for alias, e in menu.items()]
    }
    response_format = ("Path history, reasoning notes, and the current node are reference context, not candidate lists. "
                       "Choose next-hop nodes only from allowed_next_hop_ids and candidate_menu. "
                       "Select at most " + str(payload["max_selected_nodes"]) + " distinct menu IDs; fewer or STOP are allowed. "
                       "Do not repeat GRAPH_DATA. Return the decision/candidates JSON specified in the system prompt.")
    prompt = "<GRAPH_DATA>\n" + json.dumps(payload, ensure_ascii=False) + "\n</GRAPH_DATA>\n" + response_format
    return {"images": images, "text": prompt, "system_prompt": agent_prompt}

class Navigator:
    def __init__(self, vlm, batch_size=1, cache_images=False):
        self.signature = navigator_signature(batch_size)
        self.vlm = vlm
        self.batch_size = batch_size
        self.cache_images = cache_images

    def query(self, graph, record, hypothesis, beam, menu):
        self.last_query = {"mode": "json", "attempts": 0, "rejected_candidates": [], "errors": []}
        return self._select(navigation_request(graph, record, hypothesis, beam, menu), menu, hypothesis)

    def query_group(self, graph, record, hypothesis, beam_menus):
        size = getattr(self, "batch_size", 1)
        if not 1 <= len(beam_menus) <= size:
            raise ValueError("Invalid navigation query group size")
        if size == 1:
            beam, menu = beam_menus[0]
            self.active_query = {"history": beam["node_ids"], "menu_sha256": stable_hash(menu)}
            selected = self.query(graph, record, hypothesis, beam, menu)
            yield beam, menu, selected, self.last_query
            return
        self.last_query = {"mode": "batch", "attempts": 1, "rejected_candidates": [], "errors": [], "batch_size": len(beam_menus)}
        requests = []
        for beam, menu in beam_menus:
            self.active_query = {"history": beam["node_ids"], "menu_sha256": stable_hash(menu)}
            requests.append(navigation_request(graph, record, hypothesis, beam, menu))
        replies = self.vlm.generate_batch(requests, 768, cache_images=getattr(self, "cache_images", False))
        if not isinstance(replies, (list, tuple)) or len(replies) != len(requests):
            raise ValueError("Navigation batch response count differs from request count")
        for (beam, menu), request, response in zip(beam_menus, requests, replies):
            self.active_query = {"history": beam["node_ids"], "menu_sha256": stable_hash(menu)}
            try:
                selected = self._select(request, menu, hypothesis, response)
            finally:
                self.last_query["batch_size"] = len(requests)
            yield beam, menu, selected, self.last_query

    def _select(self, request, menu, hypothesis, first_response=_NO_RESPONSE):
        self.last_query = {"mode": "json", "attempts": 0, "rejected_candidates": [], "errors": []}
        images, prompt, agent_prompt = request["images"], request["text"], request["system_prompt"]
        last = None
        for attempt in range(SETTINGS["request_retries"] + 1):
            rejected = []
            self.last_query["attempts"] += 1
            try:
                if attempt == 0 and first_response is not _NO_RESPONSE:
                    text = first_response
                else:
                    text = self.vlm.generate(images, prompt + ("\nThe previous answer was invalid: " + str(last) + ". Choose actual menu ids, not the input data or a schema. Keep the same selection criteria and output schema." if attempt else ""), 768, system_prompt=agent_prompt)
                return parse_selection(text, menu, rejected)
            except Exception as exc:
                last = exc
                self.last_query["errors"].append({"attempt": attempt + 1, "error": str(exc)[:800]})
                if "out of memory" in str(exc).lower():
                    raise
            finally:
                self.last_query["rejected_candidates"].extend(dict(item, attempt=attempt + 1) for item in rejected)
        if not hasattr(self.vlm, "choose"):
            raise ValueError("Navigation request failed: " + str(last))
        self.last_query["mode"] = "native_trie"
        selected = []
        remaining = dict(menu)
        for rank in range(SETTINGS["beam_width"]):
            choices = ["STOP"] + [nid + "|" + str(score / 10) for nid in remaining for score in range(1, 11)]
            instruction = (prompt + "\nUse constrained choice mode. Return only STOP if no remaining neighbor helps. Otherwise return one exact node ID followed by | and a relevance score from 0.1 to 1.0. "
                           "Previously selected IDs: " + json.dumps([e["target"] for e, _ in selected]) + ". Remaining allowed node IDs: " + json.dumps(list(remaining)))
            answer = self.vlm.choose(images, instruction, choices, system_prompt=agent_prompt)
            if answer == "STOP":
                break
            nid, score = answer.rsplit("|", 1)
            edge = remaining.pop(nid)
            reason = self.vlm.generate(images, prompt + "\nYou selected " + nid + ". Give one brief content-grounded reason for this next hop under the " + hypothesis + " hypothesis. Do not output JSON.", 64, system_prompt=agent_prompt)
            reason = " ".join(reason.split()[:30])
            if not reason:
                raise ValueError("Constrained choice had no semantic rationale")
            selected.append((dict(edge, navigation_reason=reason, decoding="native_trie"), float(score)))
            if not remaining:
                break
        return selected

    def search(self, graph, record, hypothesis):
        self.failed_search = None
        adj = adjacency(graph)
        beams = [{"node_ids": [graph["root"]], "edge_ids": [], "scores": [], "reasons": [], "terminal": False}]
        trace = []
        calls = 0
        batch_size = getattr(self, "batch_size", 1)
        for depth in range(SETTINGS["max_hops"]):
            candidates = []
            pending = []
            for beam in beams:
                if beam["terminal"]:
                    candidates.append(beam)
                    continue
                menu = menu_for(graph, adj, beam)
                if menu:
                    pending.append((beam, menu))
                else:
                    candidates.append(dict(beam, terminal=True))
            for offset in range(0, len(pending), batch_size):
                group = pending[offset:offset + batch_size]
                self.active_query = {"history": group[0][0]["node_ids"], "menu_sha256": stable_hash(group[0][1])}
                try:
                    for beam, menu, selected, info in self.query_group(graph, record, hypothesis, group):
                        calls += 1
                        trace.append({"depth": depth, "history": beam["node_ids"], "menu_sha256": stable_hash(menu), "selected_edge_ids": [e["id"] for e, _ in selected], "scores": [s for _, s in selected], "reasons": [e["navigation_reason"] for e, _ in selected], "decoding": [e.get("decoding", "json") for e, _ in selected], "query_info": info})
                        if not selected:
                            candidates.append(dict(beam, terminal=True))
                        else:
                            for edge, score in selected:
                                # Extend the current path by one observed edge
                                new = {"node_ids": beam["node_ids"] + [edge["target"]], "edge_ids": beam["edge_ids"] + [edge["id"]], "scores": beam["scores"] + [score], "reasons": beam["reasons"] + [edge["navigation_reason"]], "terminal": False}
                                validate_path(graph, new)
                                candidates.append(new)
                except Exception as exc:
                    failure = {"depth": depth, **self.active_query,
                               "query_info": getattr(self, "last_query", {}), "error": str(exc)[:1000]}
                    if batch_size > 1:
                        failure["batch_histories"] = [item["node_ids"] for item, _ in group]
                    self.failed_search = {"status": "FAILED", "hypothesis": hypothesis, "paths": [],
                                          "calls": calls + 1, "trace": trace + [failure], "error": str(exc)[:1000]}
                    raise
            beams = rank_beams(graph, candidates)
            if not beams or all(b["terminal"] for b in beams):
                break
        paths = [dict(b, stop_reason="model_or_no_neighbors" if b["terminal"] else "max_hops") for b in beams if len(b["node_ids"]) >= 2]
        for path in paths:
            validate_path(graph, path)
        return {"status": "PASS" if paths else "NO_EVIDENCE", "paths": paths, "calls": calls, "trace": trace}

def generate_evidence(navigator, items):
    done = failed = 0
    for _, _, record in items:
        check_space()
        sid = record["id"]
        vlm = getattr(navigator, "vlm", None)
        if vlm is not None and hasattr(vlm, "reset_call_count"):
            vlm.reset_call_count()
        graph = read_json(graph_path(sid))
        validate_graph(graph)
        sig = stable_hash({"graph": graph["sha256"], "navigator": navigator.signature})
        target = evidence_path(sid)
        # Check for already processed samples in output dir
        if target.exists():
            old = read_json(target)
            # Validate cached evidence against the current graph
            if old.get("status") == "PASS" and old.get("signature") == sig:
                for direction in ("fake", "real"):
                    for path in old[direction]["paths"]:
                        validate_path(graph, path)
                done += 1
                print(json.dumps({"phase": "evidence", "id": sid, "resumed": True}), flush=True)
                continue
        start = time.monotonic()
        result = {"version": SETTINGS["version"], "status": "PASS", "id": sid, "signature": sig, "graph_sha256": graph["sha256"], "navigator_signature": navigator.signature}
        try:
            for direction in ("fake", "real"):
                direction_calls = getattr(vlm, "call_count", None) if vlm is not None else None
                result[direction] = navigator.search(graph, record, direction)
                if direction_calls is not None:
                    result[direction]["vlm_calls"] = int(getattr(vlm, "call_count", direction_calls) - direction_calls)
            done += 1
        except Exception as exc:
            result.update(status="FAILED", error=str(exc)[:1000])
            failed_search = getattr(navigator, "failed_search", None)
            if failed_search is not None:
                result[failed_search["hypothesis"]] = failed_search
            failed += 1
            if "out of memory" in str(exc).lower():
                save_json(target, result)
                raise
        result["seconds"] = round(time.monotonic() - start, 3)
        if vlm is not None and hasattr(vlm, "call_count"):
            result["vlm_calls"] = int(vlm.call_count)
        # Persist each completed sample atomically
        save_json(target, result)
        print(json.dumps({"phase": "evidence", "id": sid, "status": result["status"], "seconds": result["seconds"], "calls": sum(result.get(d, {}).get("calls", 0) for d in ("fake", "real")), "vlm_calls": result.get("vlm_calls")}), flush=True)
    return {"status": "PASS" if not failed else "FAILED", "completed": done, "failed": failed}
