"""Local-pool MCTS evidence search.

This module keeps the T2Agent search mechanics (Node, UCT selection, rollout,
and backpropagation) while replacing its web tools with the already supplied
DSR graph.  It is deliberately optional: the existing beam Navigator remains
the default and this module is imported only for ``--navigator mcts_local``.

The search is run independently for the ``fake`` and ``real`` hypotheses.  A
tree score is not a truth label.  It measures how useful the supplied path is
for the current branch, and the final DSR Judge still receives both branches.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from config import MILKZ, SETTINGS, resolve_image_path
from utils import model_signature, stable_hash
from agents.language import json_response
from agents.navigation import Navigator, menu_for, node_summary
from dataprocessing.graphs import adjacency


try:
    # These are the paper implementation's tree primitives.  Keeping the
    # import local to this optional module leaves the standard DSR path
    # independent of the vendored reference package.
    from t2agent.search.mcts import backpropagate, select_node
    from t2agent.search.node import Node
except ImportError as exc:  # pragma: no cover - exercised only on misconfigured hosts
    raise ImportError(
        "mcts_local requires the vendored T2Agent package on PYTHONPATH"
    ) from exc


VALUE_SYSTEM = (
    "You are the value judge inside an evidence-search tree. Use only the "
    "supplied news and graph-node content. Do not browse, invent sources, or "
    "decide the final real/fake label. Score the current trajectory under its "
    "stated hypothesis. Missing or ambiguous content is not strong evidence. "
    "Use the original value-model convention: each score is an integer from "
    "1 to 10, where 1 means unusable and 10 means very strong. A relevant "
    "but indirect local node should normally be 3--5; reserve 1 for empty, "
    "unrelated, or malformed content. Do not require an external source that "
    "is absent from the local pool. Return only "
    "one JSON object with numeric fields trajectory_quality and "
    "result_confidence."
)

VALUE_PROMPT = """\
News title: {title}
News body: {body}
Current hypothesis: {hypothesis}

Evidence trajectory (all nodes are supplied by the local graph):
{trajectory}

Score the trajectory in two independent dimensions using integers from 1 to 10:
1. trajectory_quality: directness, specificity, and internal coherence of the
   supplied nodes as an evidence path (not the truth of the news).
2. result_confidence: how strongly these supplied nodes support the current
   hypothesis, with uncertainty and missing information scored low.

Calibration rubric: 1 = empty/unrelated/malformed; 3 = relevant but indirect
local context; 5 = a concrete, coherent local clue; 8 = multiple mutually
consistent local clues; 10 = exceptionally direct local evidence. Do not output
1 merely because the path is not a web fact-check.

Return one JSON object with integer fields trajectory_quality and result_confidence.
"""


def _bounded_float(value, default):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    return max(0.0, min(1.0, value)) if math.isfinite(value) else float(default)


def _value_score(value, default=0.1):
    """Normalize paper-style 1--10 scores, accepting old 0--1 responses."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(value):
        return float(default)
    if 1.0 <= value <= 10.0:
        value /= 10.0
    elif 0.0 <= value <= 1.0:
        # Preserve the paper's nonzero minimum when a conservative model emits
        # an out-of-contract zero for an ambiguous trajectory.
        value = max(0.1, value)
    else:
        return float(default)
    return max(0.1, min(1.0, value))


def _env_int(name, default, minimum=1, maximum=10_000):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return value


def _env_float(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not 0.0 <= value <= 1.0 or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return value


class MCTSPoolNavigator:
    """T2Agent-style MCTS over a DSR graph evidence pool.

    ``Navigator.query`` remains the actor/expansion policy, so candidate
    selection still follows the DSR hypothesis prompts and only sees the
    current graph menu.  The extra value call is the T2Agent-style judge stage
    and returns the two scores used by rollout and UCT backpropagation.
    """

    def __init__(
        self,
        vlm,
        *,
        simulations=None,
        rollout_depth=None,
        value_alpha=None,
        stop_threshold=None,
        probe_local_successor=False,
        batch_size=1,
        cache_images=False,
    ):
        self.vlm = vlm
        self.delegate = Navigator(vlm, batch_size=batch_size, cache_images=cache_images)
        self.simulations = simulations if simulations is not None else _env_int("DSR_MCTS_SIMULATIONS", 8, 1, 10_000)
        self.rollout_depth = rollout_depth if rollout_depth is not None else _env_int("DSR_MCTS_ROLLOUT_DEPTH", 3, 1, 100)
        self.value_alpha = value_alpha if value_alpha is not None else _env_float("DSR_MCTS_VALUE_ALPHA", 0.5)
        self.stop_threshold = stop_threshold if stop_threshold is not None else _env_float("DSR_MCTS_STOP_THRESHOLD", 0.85)
        self.probe_local_successor = probe_local_successor
        if not isinstance(self.simulations, int) or self.simulations < 1:
            raise ValueError("simulations must be a positive integer")
        if not isinstance(self.rollout_depth, int) or self.rollout_depth < 1:
            raise ValueError("rollout_depth must be a positive integer")
        self.max_hops = int(SETTINGS["max_hops"])
        self.beam_width = int(SETTINGS["beam_width"])
        self._value_cache = {}
        self._calls = 0
        self._trace = []
        self.signature = stable_hash({
            "mode": "mcts_local_pool_v3",
            "probe_local_successor": self.probe_local_successor,
            "model": model_signature(SETTINGS["vlm"]),
            "delegate": self.delegate.signature,
            "value_system": VALUE_SYSTEM,
            "value_prompt": VALUE_PROMPT,
            "simulations": self.simulations,
            "rollout_depth": self.rollout_depth,
            "value_alpha": self.value_alpha,
            "stop_threshold": self.stop_threshold,
            "max_hops": self.max_hops,
            "beam_width": self.beam_width,
        })

    @staticmethod
    def _root_images(record):
        images = []
        for image in record.get("images", []):
            path = resolve_image_path(image["path"])
            if not path.is_relative_to(MILKZ) or not path.is_file():
                raise ValueError("Missing root image: " + str(path))
            images.append(str(path))
        return images

    @staticmethod
    def _root_question(record, hypothesis):
        return (
            "News title: " + str(record.get("title", ""))
            + "\nNews body: " + str(record.get("text", ""))[:2000]
            + "\nCurrent hypothesis: " + hypothesis
        )

    @staticmethod
    def _meta(node):
        value = getattr(node, "_pool_meta", None)
        if value is None:
            raise ValueError("MCTS node has no local-pool metadata")
        return value

    def _root(self, graph, record, hypothesis):
        root_id = graph["root"]
        root = Node(
            state=None,
            question=self._root_question(record, hypothesis),
            image_path=None,
            image_tensor=None,
            image_size=None,
            sub_task=hypothesis,
        )
        root._pool_meta = {
            "node_ids": [root_id],
            "edge_ids": [],
            "scores": [],
            "reasons": [],
            "quality": 0.0,
            "confidence": 0.0,
        }
        return root

    def _beam(self, node):
        meta = self._meta(node)
        return {
            "node_ids": list(meta["node_ids"]),
            "edge_ids": list(meta["edge_ids"]),
            "scores": list(meta["scores"]),
            "reasons": list(meta["reasons"]),
            "terminal": bool(node.is_terminal),
        }

    def _trajectory_text(self, graph, node):
        meta = self._meta(node)
        lines = []
        for index, node_id in enumerate(meta["node_ids"]):
            summary = node_summary(graph, node_id)
            edge = "ROOT" if index == 0 else meta["edge_ids"][index - 1]
            reason = "" if index == 0 else meta["reasons"][index - 1]
            lines.append(json.dumps({"edge": edge, "node": summary, "selection_reason": reason}, ensure_ascii=False))
        return "\n".join(lines)

    def _expand(self, graph, record, hypothesis, adj, node):
        """Expand one tree node using only its graph-adjacent evidence pool."""
        if node.is_terminal:
            return []
        meta = self._meta(node)
        if node.depth >= self.max_hops or len(meta["node_ids"]) >= int(SETTINGS["max_nodes"]):
            node.is_terminal = True
            # A local evidence path ending at the graph boundary is not a
            # failed final answer.  Keep the T2Agent terminal/backprop code,
            # but use a neutral reward so evidence scarcity is not converted
            # into the paper's -1 terminal penalty.
            node.reward = None
            meta["stop_reason"] = "depth_limit"
            self._expansions.append({"path": meta["node_ids"], "outcome": "depth_limit"})
            return []
        menu = menu_for(graph, adj, self._beam(node))
        if not menu:
            node.is_terminal = True
            node.reward = None
            meta["stop_reason"] = "no_legal_neighbor"
            self._expansions.append({"path": meta["node_ids"], "outcome": "no_legal_neighbor"})
            return []
        selected = self.delegate.query(graph, record, hypothesis, self._beam(node), menu)
        attempts = int(getattr(self.delegate, "last_query", {}).get("attempts", 1))
        self._calls += max(1, attempts)
        outcome = "expanded" if selected else "actor_stop"
        if not selected and node.depth > 0 and self.probe_local_successor and not self._probe_used:
            edge = next(iter(menu.values()))
            selected = [(dict(edge, navigation_reason="Diagnostic probe of a legal neighbor after actor STOP."), 0.0)]
            self._probe_used = True
            outcome = "actor_stop_then_probe"
        if selected and node.depth == 0 and self.probe_local_successor and not self._probe_used:
            def can_continue(edge):
                target = edge["target"]
                return any(hop["target"] not in {graph["root"], target} for hop in adj[target])

            if not any(can_continue(edge) for edge, _ in selected):
                eligible = (edge for edge in menu.values() if can_continue(edge))
                edge = next(eligible, None)
                if edge is not None:
                    last = min(range(len(selected)), key=lambda i: selected[i][1])
                    selected[last] = (
                        dict(edge, navigation_reason="Diagnostic probe of a root neighbor with a legal second hop."),
                        0.0,
                    )
                    self._probe_used = True
                    outcome = "expanded_with_second_hop_probe"
        self._expansions.append({
            "path": meta["node_ids"], "outcome": outcome, "legal_neighbors_in_menu": len(menu),
        })
        children = []
        for edge, score in selected:
            target = edge["target"]
            reason = str(edge.get("navigation_reason", ""))[:800]
            child_meta = {
                "node_ids": meta["node_ids"] + [target],
                "edge_ids": meta["edge_ids"] + [edge["id"]],
                "scores": meta["scores"] + [float(score)],
                "reasons": meta["reasons"] + [reason],
                "quality": 0.0,
                "confidence": 0.0,
            }
            summary = node_summary(graph, target)
            child = Node(
                state={
                    "thought": reason,
                    "action": "LOCAL_POOL[" + target + "]",
                    "observation": json.dumps(summary, ensure_ascii=False)[:1200],
                },
                question=node.question,
                image_path=node.image_path,
                image_tensor=node.image_tensor,
                image_size=node.image_size,
                parent=node,
                sub_task=hypothesis,
            )
            child._pool_meta = child_meta
            children.append(child)
        node.children.extend(children)
        self._explored_nodes.extend(children)
        meta["expanded_children"] = bool(children)
        if not children:
            node.is_terminal = True
            node.reward = None
            meta["stop_reason"] = "actor_stop"
        return children

    def _score(self, graph, record, hypothesis, node, images):
        meta = self._meta(node)
        key = (hypothesis, tuple(meta["node_ids"]), tuple(meta["edge_ids"]))
        if key in self._value_cache:
            quality, confidence, source, raw_response = self._value_cache[key]
        else:
            prompt = VALUE_PROMPT.format(
                title=str(record.get("title", ""))[:1000],
                body=str(record.get("text", ""))[:2000],
                hypothesis=hypothesis,
                trajectory=self._trajectory_text(graph, node),
            )
            source = "vlm"
            raw_response = ""
            try:
                text = self.vlm.generate(images, prompt, 192, system_prompt=VALUE_SYSTEM)
                self._calls += 1
                raw_response = str(text)[:800]
                parsed = json_response(text)
                quality = _value_score(parsed.get("trajectory_quality"))
                confidence = _value_score(parsed.get("result_confidence"))
                if not isinstance(parsed.get("trajectory_quality"), (int, float)) or not isinstance(parsed.get("result_confidence"), (int, float)):
                    raise ValueError("value fields must be numeric")
            except Exception as exc:
                # Keep a deterministic, label-free fallback just as the paper
                # implementation does when a value response cannot be parsed.
                source = "selection_score_fallback:" + str(exc)[:160]
                fallback = meta["scores"][-1] if meta["scores"] else 0.1
                quality = confidence = _bounded_float(fallback, 0.1)
            self._value_cache[key] = (quality, confidence, source, raw_response)
        meta["quality"] = quality
        meta["confidence"] = confidence
        meta["value_source"] = source
        meta["value_response"] = raw_response
        node.value = self.value_alpha * quality + (1.0 - self.value_alpha) * confidence
        # Reward means “the branch has enough usable evidence for this search
        # hypothesis”, never “the news is fake/real”.
        if node.value >= self.stop_threshold:
            node.is_terminal = True
            node.reward = 1
        return node.value

    def _evaluate_children(self, graph, record, hypothesis, parent, images):
        values = []
        for child in parent.children:
            values.append(self._score(graph, record, hypothesis, child, images))
        return values

    def _rollout(self, graph, record, hypothesis, start, adj, images):
        node = start
        values = []
        for _ in range(self.rollout_depth):
            if node.is_terminal:
                break
            if not node.children:
                self._expand(graph, record, hypothesis, adj, node)
            if not node.children:
                break
            self._evaluate_children(graph, record, hypothesis, node, images)
            node = max(node.children, key=lambda child: (float(child.value), int(child.visits), tuple(self._meta(child)["node_ids"])))
            values.append(float(node.value))
            if node.is_terminal:
                break
        mean_value = sum(values) / len(values) if values else float(node.value)
        rollout_value = 0.5 * mean_value + 0.5 * (1.0 if node.reward == 1 else 0.0)
        return node, _bounded_float(rollout_value, 0.0)

    def _path_record(self, node):
        meta = self._meta(node)
        return {
            "node_ids": list(meta["node_ids"]),
            "edge_ids": list(meta["edge_ids"]),
            "scores": list(meta["scores"]),
            "reasons": list(meta["reasons"]),
            "terminal": bool(node.is_terminal),
            "mcts_value": float(node.value),
            "visits": int(node.visits),
            "trajectory_quality": float(meta["quality"]),
            "result_confidence": float(meta["confidence"]),
            "value_source": meta.get("value_source", "unknown"),
            "value_response": meta.get("value_response", ""),
            "stop_reason": "sufficient_branch_evidence" if node.reward == 1 else meta.get("stop_reason", "search_frontier"),
        }

    def search(self, graph, record, hypothesis):
        if hypothesis not in ("fake", "real"):
            raise ValueError("MCTS evidence search accepts only fake or real hypotheses")
        started = time.monotonic()
        adj = adjacency(graph)
        images = self._root_images(record)
        root = self._root(graph, record, hypothesis)
        self._value_cache = {}
        self._calls = 0
        self._trace = []
        self._expansions = []
        self._explored_nodes = []
        self._probe_used = False
        for simulation in range(self.simulations):
            selected = select_node(root)
            if selected is None:
                break
            if selected.is_terminal:
                if selected.reward == 1:
                    break
                continue
            if self._meta(selected).get("expanded_children"):
                if selected is root:
                    break
                selected.is_terminal = True
                selected.reward = None
                continue
            children = self._expand(graph, record, hypothesis, adj, selected)
            if not children:
                backpropagate(selected, 0.0)
                continue
            self._evaluate_children(graph, record, hypothesis, selected, images)
            best_child = max(children, key=lambda child: (float(child.value), tuple(self._meta(child)["node_ids"])))
            terminal, rollout_value = self._rollout(graph, record, hypothesis, best_child, adj, images)
            backpropagate(terminal, rollout_value)
            self._trace.append({
                "simulation": simulation + 1,
                "selected": list(self._meta(selected)["node_ids"]),
                "expanded": [list(self._meta(child)["node_ids"]) for child in children],
                "rollout_terminal": list(self._meta(terminal)["node_ids"]),
                "rollout_value": rollout_value,
                "terminal_reward": int(terminal.reward == 1),
            })
            if terminal.reward == 1:
                break

        candidates = []
        # T2Agent prunes exhausted subtrees from the search frontier. Their
        # completed local paths remain evidence candidates.
        for node in self._explored_nodes:
            if self._meta(node).get("expanded_children") and node.reward != 1:
                continue
            candidates.append(node)
        candidates.sort(key=lambda node: (
            -int(node.reward == 1),
            -float(node.value),
            -int(node.visits),
            tuple(self._meta(node)["node_ids"]),
        ))
        paths = [self._path_record(node) for node in candidates[: self.beam_width]]
        return {
            "status": "PASS" if paths else "NO_EVIDENCE",
            "paths": paths,
            "calls": self._calls,
            "simulations": len(self._trace),
            "trace": self._trace,
            "expansions": self._expansions,
            "seconds": round(time.monotonic() - started, 3),
        }
