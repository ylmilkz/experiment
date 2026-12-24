import json
import re
import pytest

import agents.navigation as navigation
import agents.mcts_pool as mcts_pool
from agents.mcts_pool import MCTSPoolNavigator


class FakeVLM:
    def __init__(self):
        self.calls = []

    def generate(self, images, text, max_tokens, system_prompt=None):
        self.calls.append((images, text, max_tokens, system_prompt))
        if "trajectory_quality" in text:
            return '{"trajectory_quality": 0.8, "result_confidence": 0.7}'
        match = re.search(r'allowed_next_hop_ids":\s*(\[[^\]]*\])', text)
        if not match:
            return '{"decision":"stop","candidates":[]}'
        ids = json.loads(match.group(1))
        if not ids:
            return '{"decision":"stop","candidates":[]}'
        return json.dumps({"decision": "continue", "candidates": [{"id": ids[0], "score": 0.8, "reason": "direct local evidence"}]})


@pytest.mark.parametrize("probe", [False, True])
@pytest.mark.parametrize("root_dead_end", [False, True])
def test_mcts_pool_keeps_dual_scores_and_paths(monkeypatch, probe, root_dead_end):
    monkeypatch.setattr(navigation, "model_signature", lambda name: "test-model")
    monkeypatch.setattr(mcts_pool, "model_signature", lambda name: "test-model")
    graph = {
        "root": "news:n1",
        "nodes": {
            "news:n1": {"type": "news", "text": "headline"},
            "post:p1": {"type": "post", "text": "specific supporting comment"},
            "post:p2": {"type": "post", "text": "follow-up detail"},
        },
        "edges": [
            {"id": "e1", "source": "news:n1", "target": "post:p1", "type": "reply_to"},
            {"id": "e2", "source": "post:p1", "target": "post:p2", "type": "reply_to"},
        ],
        "pagerank": {"news:n1": 0.4, "post:p1": 0.35, "post:p2": 0.25},
    }
    if root_dead_end:
        graph["nodes"]["post:dead"] = {"type": "post", "text": "unrelated"}
        graph["edges"].append({"id": "e3", "source": "news:n1", "target": "post:dead", "type": "reply_to"})
        graph["pagerank"]["post:dead"] = 0.5
    record = {"id": "n1", "title": "headline", "text": "body", "images": []}
    navigator = MCTSPoolNavigator(
        FakeVLM(), simulations=3, rollout_depth=2, stop_threshold=0.95, probe_local_successor=probe,
    )
    query = navigator.delegate.query
    navigator.delegate.query = lambda g, r, h, beam, menu: (
        query(g, r, h, beam, menu) if root_dead_end or len(beam["node_ids"]) == 1 else []
    )
    for hypothesis in ("fake", "real"):
        result = navigator.search(graph, record, hypothesis)
        assert result["status"] == "PASS"
        path = result["paths"][0]
        if probe:
            assert path["node_ids"] == ["news:n1", "post:p1", "post:p2"]
        else:
            assert path["node_ids"] == ["news:n1", "post:dead" if root_dead_end else "post:p1"]
        assert "trajectory_quality" in path and "result_confidence" in path
        assert result["calls"] > 0
        outcomes = [event["outcome"] for event in result["expansions"]]
        event = "expanded_with_second_hop_probe" if root_dead_end else "actor_stop_then_probe"
        assert outcomes.count(event) == int(probe)
        assert path["stop_reason"] == ("no_legal_neighbor" if probe or root_dead_end else "actor_stop")
