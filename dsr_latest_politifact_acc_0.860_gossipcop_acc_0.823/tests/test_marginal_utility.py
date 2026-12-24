import json

from agents.marginal_utility import MarginalUtilityNavigator, new_evidence, utility


def test_duplicate_cannot_increase_coverage():
    original = {"question": "1", "strength": 1, "content_group": "source-a"}
    duplicate = {"question": "2", "strength": 2, "content_group": "source-a"}
    upgrade = {"question": "1", "strength": 2, "content_group": "source-b"}
    assert new_evidence([original], [duplicate, upgrade]) == [upgrade]
    assert utility([original, upgrade]) == 1


class FakeVLM:
    def generate(self, images, text, max_tokens, system_prompt):
        return '{"questions": ["Was the library open on Sunday?"]}'

    def choose(self, images, text, choices, system_prompt):
        row = json.loads(text)
        if row["observation"].startswith("I borrowed"):
            return "FACT_1"
        return "REJECT"


def test_rollout_acquires_grounded_two_hop_evidence_within_budget():
    graph = {
        "root": "news:n1",
        "sha256": "test-fixture",
        "nodes": {
            "news:n1": {"type": "news", "text": "Library reopening"},
            "post:p1": {"type": "post", "text": "Does anyone have details?"},
            "post:p2": {"type": "post", "text": "I borrowed a book at the library on Sunday."},
        },
        "edges": [
            {"id": "e1", "source": "news:n1", "target": "post:p1", "type": "mention_by"},
            {"id": "e2", "source": "post:p1", "target": "post:p2", "type": "reply_to"},
        ],
        "pagerank": {"news:n1": 0.4, "post:p1": 0.35, "post:p2": 0.25},
    }
    record = {"id": "n1", "title": "Library reopening", "text": "The library changed its hours."}
    result = MarginalUtilityNavigator(FakeVLM(), call_budget=3).search(graph, record)
    assert result["status"] == "EVIDENCE_FOUND"
    assert result["vlm_calls"] == 2
    assert result["evidence"][0]["edge_ids"] == ["e1", "e2"]
    assert result["unresolved_questions"] == ["2"]
    assert result["trace"][0]["gain"] == 1
