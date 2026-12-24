import json
import math
import sqlite3
from pathlib import Path
from config import BASE, RUN, SETTINGS, NODE_TYPES, EDGE_TYPES, resolve_data_reference
from utils import stable_hash, save_json, graph_path, check_space

GRAPH_DIRECTION_POLICY = "paper-relation-directions-v1"
BIDIRECTIONAL_RELATIONS = frozenset(("mention_topic", "mention_image", "cooccurrence"))
RELATION_ENDPOINTS = {
    "mention_by": {("news", kind) for kind in ("post", "user", "topic", "image")},
    "reply_to": {("post", "post")},
    "authorship": {("post", "user")},
    "mention_topic": {("post", "topic")},
    "mention_image": {("post", "image")},
    "user_topic": {("user", "topic")},
    "user_image": {("user", "image")},
    "cooccurrence": {("image", "image")},
}

def valid_author(value):
    return str(value or "").strip().lower() not in {"", "none", "nan", "[deleted]", "[removed]", "null"}

def validate_graph(graph):
    if graph.get("direction_policy") != GRAPH_DIRECTION_POLICY:
        raise ValueError("Old graph direction policy; rebuild graphs before evidence search")
    nodes = graph["nodes"]
    if graph["root"] not in nodes or nodes[graph["root"]]["type"] != "news":
        raise ValueError("Invalid graph root")
    for key, node in nodes.items():
        if node["type"] not in NODE_TYPES or node["type"] == "PAD":
            raise ValueError("Unknown node type: " + key)
    seen = set()
    for edge in graph["edges"]:
        if edge["id"] in seen or edge["source"] not in nodes or edge["target"] not in nodes:
            raise ValueError("Invalid graph edge")
        if edge["type"] not in EDGE_TYPES or edge["type"] in ("PAD", "ROOT") or not edge.get("provenance"):
            raise ValueError("Unsupported edge")
        base, reverse = (edge["type"][:-8], True) if edge["type"].endswith(":reverse") else (edge["type"], False)
        if reverse and base not in BIDIRECTIONAL_RELATIONS:
            raise ValueError("Unexpected reverse relation: " + edge["type"])
        pair = (nodes[edge["source"]]["type"], nodes[edge["target"]]["type"])
        if (pair[::-1] if reverse else pair) not in RELATION_ENDPOINTS.get(base, set()):
            raise ValueError("Relation endpoint types differ: " + edge["type"])
        seen.add(edge["id"])
    lookup = {edge["id"]: edge for edge in graph["edges"]}
    for edge in graph["edges"]:
        if edge["type"].endswith(":reverse"):
            forward = lookup.get(edge["provenance"].get("reverse_of"))
            if forward is None or forward["type"] + ":reverse" != edge["type"] or (forward["source"], forward["target"]) != (edge["target"], edge["source"]):
                raise ValueError("Reverse relation does not match a forward edge")
        elif edge["type"] in BIDIRECTIONAL_RELATIONS:
            reverse = lookup.get(edge["id"] + "r")
            if reverse is None or reverse["provenance"].get("reverse_of") != edge["id"] or reverse["type"] != edge["type"] + ":reverse" or (reverse["source"], reverse["target"]) != (edge["target"], edge["source"]):
                raise ValueError("Bidirectional relation is missing its reverse edge")
    if set(graph["pagerank"]) != set(nodes):
        raise ValueError("PageRank coverage differs")
    if not all(math.isfinite(v) and v >= 0 for v in graph["pagerank"].values()) or not math.isclose(sum(graph["pagerank"].values()), 1.0, abs_tol=1e-6):
        raise ValueError("PageRank is not finite and normalized")
    copy = dict(graph)
    actual = copy.pop("sha256")
    if stable_hash(copy) != actual:
        raise ValueError("Graph hash differs")
    return True

def adjacency(graph):
    result = {k: [] for k in graph["nodes"]}
    for e in graph["edges"]:
        result[e["source"]].append(e)
    return {k: sorted(v, key=lambda e: (e["target"], e["type"], e["id"])) for k, v in result.items()}

def validate_path(graph, path):
    ids, edges = path["node_ids"], path["edge_ids"]
    if len(ids) < 2 or ids[0] != graph["root"] or len(ids) > SETTINGS["max_nodes"]:
        raise ValueError("Invalid path root or length")
    if len(edges) != len(ids) - 1 or len(ids) != len(set(ids)):
        raise ValueError("Path alignment or cycle error")
    lookup = {e["id"]: e for e in graph["edges"]}
    for i, eid in enumerate(edges):
        if eid not in lookup or lookup[eid]["source"] != ids[i] or lookup[eid]["target"] != ids[i + 1]:
            raise ValueError("Nonadjacent path hop")
    return True

class ObservedRelations:
    def __init__(self):
        from config import DATASET_NAME
        self.db = None
        if DATASET_NAME != "fakeddit":
            return
        report = json.loads((BASE / "fakeddit_preprocessing_report.json").read_text())
        p = resolve_data_reference(report["work_index"])
        if not p.is_file():
            raise FileNotFoundError("Original comment index required for reply provenance")
        self.db = sqlite3.connect(p.as_uri() + "?mode=ro&immutable=1", uri=True)

    def posts(self, raw_sid):
        return {str(r["id"]): r for (payload,) in self.db.execute("SELECT payload FROM comments WHERE submission=?", (raw_sid,)) for r in [json.loads(payload)]}

    def close(self):
        if self.db is not None:
            self.db.close()

def build_graph(record, topics, raw_posts):
    import networkx as nx
    sid = record["id"]
    root = "news:" + sid
    nodes = {root: {"type": "news", "text": "\n".join(x for x in [record.get("title", ""), record.get("text", "")] if x), "source_id": sid}}
    edges = []
    edge_keys = set()

    def connect(a, b, relation, provenance):
        if a == b or (a, b, relation) in edge_keys:
            return
        edge_keys.add((a, b, relation))
        eid = stable_hash([a, b, relation])[:24]
        edges.append({"id": eid, "source": a, "target": b, "type": relation, "provenance": provenance})
        if relation in BIDIRECTIONAL_RELATIONS:
            edges.append({"id": eid + "r", "source": b, "target": a, "type": relation + ":reverse", "provenance": {"reverse_of": eid}})

    posts = record.get("posts", [])
    lookup = {str(p["id"]): p for p in posts}
    author_nodes = {}
    for p in posts:
        pid = str(p["id"])
        nodes["post:" + pid] = {"type": "post", "text": p.get("text", ""), "source_id": pid}
        connect(root, "post:" + pid, "mention_by", {"basis": "submission_id", "submission": sid, "post": pid})
        profile = p.get("user_profile") or {}
        uid = str(profile.get("id") or "").strip()
        if valid_author(uid):
            un = "user:" + stable_hash(uid)[:24]
            nodes.setdefault(un, {"type": "user", "profile": profile, "source_id": uid})
            author_nodes[pid] = un
            connect("post:" + pid, un, "authorship", {"basis": "comment_author", "post": pid})
            connect(root, un, "mention_by", {"basis": "author_of_associated_comment", "post": pid})

    for pid in lookup:
        raw = raw_posts.get(pid)
        if raw is None:
            raise ValueError("Selected comment not in original index: " + pid)
        parent = str(raw.get("parent_id", "SOURCE"))
        if parent != "SOURCE" and parent in lookup and parent != pid:
            connect("post:" + pid, "post:" + parent, "reply_to", {"basis": "original_parent_id", "post": pid, "parent": parent})

    image_nodes = []
    for i, image in enumerate(record.get("images", [])):
        nid = "image:" + sid + ":" + str(i)
        nodes[nid] = {"type": "image", "path": image["path"], "url": image.get("url", "")}
        image_nodes.append(nid)
        connect(root, nid, "mention_by", {"basis": "submission_image_metadata", "image_index": i})
        url = image.get("url", "")
        for p in posts:
            if url and url in p.get("text", "").split():
                pn = "post:" + str(p["id"])
                connect(pn, nid, "mention_image", {"basis": "exact_image_url_in_comment", "post": str(p["id"])})
                if str(p["id"]) in author_nodes:
                    connect(author_nodes[str(p["id"])], nid, "user_image", {"basis": "authored_comment_with_image_url", "post": str(p["id"])})

    distributions = topics.transform([nodes[root]["text"]] + [p.get("text", "") for p in posts])
    all_topics = sorted({k for values in distributions for k, _ in values})
    topic_ids = {}
    for k in all_topics:
        nid = "topic:" + sid + ":" + str(k)
        nodes[nid] = {"type": "topic", "text": topics.text(k), "topic_index": k}
        topic_ids[k] = nid
    for k, w in distributions[0]:
        connect(root, topic_ids[k], "mention_by", {"basis": "lda_news_text", "topic": k, "probability": w})
    for p, dist in zip(posts, distributions[1:]):
        pid = str(p["id"])
        for k, w in dist:
            connect("post:" + pid, topic_ids[k], "mention_topic", {"basis": "lda_comment", "post": pid, "probability": w})
            if pid in author_nodes:
                connect(author_nodes[pid], topic_ids[k], "user_topic", {"basis": "authored_comment_topic", "post": pid, "probability": w})
    for i, a in enumerate(image_nodes):
        for b in image_nodes[i + 1:]:
            connect(a, b, "cooccurrence", {"basis": "same_submission_images"})

    nxg = nx.DiGraph()
    nxg.add_nodes_from(sorted(nodes))
    nxg.add_edges_from((e["source"], e["target"]) for e in edges)
    pr = nx.pagerank(nxg, alpha=SETTINGS["pagerank_alpha"], max_iter=300)
    safe_source = {"id": sid, "title": record.get("title"), "text": record.get("text"), "posts": posts, "images": record.get("images", [])}
    graph = {"version": SETTINGS["version"], "direction_policy": GRAPH_DIRECTION_POLICY, "news_id": sid, "root": root, "nodes": nodes, "edges": sorted(edges, key=lambda e: e["id"]), "pagerank": {k: float(pr[k]) for k in sorted(pr)}, "topic_model_signature": topics.meta["signature"], "input_sha256": stable_hash(safe_source), "no_follow_edges": True, "settings_sha256": stable_hash(SETTINGS)}
    graph["sha256"] = stable_hash(graph)
    validate_graph(graph)
    return graph

def build_graphs(items, topics):
    observed = ObservedRelations()
    done = 0
    try:
        for _, _, record in items:
            check_space()
            raw_posts = observed.posts(record["id"].removeprefix("fakeddit-")) if observed.db is not None else {
                str(post["id"]): post for post in record.get("posts", [])
            }
            graph = build_graph(record, topics, raw_posts)
            target = graph_path(record["id"])
            if target.exists():
                old = json.loads(target.read_text())
                if old["sha256"] != graph["sha256"]:
                    raise ValueError("Existing graph differs; use a new run directory")
                validate_graph(old)
            else:
                save_json(target, graph)
            done += 1
            print(json.dumps({"phase": "graphs", "completed": done, "id": record["id"], "nodes": len(graph["nodes"]), "edges": len(graph["edges"])}), flush=True)
    finally:
        observed.close()
    return {"status": "PASS", "graphs": done}
