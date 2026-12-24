# Reconstructed DSR JSON contract

This contract is inferred from the public repository, not recovered from its
missing preprocessing scripts. 

Sources:
- [Dataset loader](https://github.com/bianyufan/DSR/blob/main/src/dataset_loader.py)
- [Offline reasoner](https://github.com/bianyufan/DSR/blob/main/src/agents/offline_reasoning.py)
- [DSR paper](https://aclanthology.org/2026.findings-acl.1601.pdf), Section 3,
  Section 5.1 footnote, Appendices B/F/G.

One UTF-8 JSON document represents one news item. The loader expects:

| Field | Contract | Reconstruction |
|---|---|---|
| `id` | string, root ID used in paths | `fakeddit-<submission_id>` or domain-prefixed FakeNewsNet article ID |
| `title` | string | Fakeddit clean_title with title fallback; hydrated article headline |
| `text` | string | article body or observed selftext; empty if absent, never invented |
| `label` | exactly `real` or `fake` | loader maps `fake` to 1 and everything else to 0; we reject unknown labels |
| `posts` | list of dictionaries | actual Reddit comments or hydrated Twitter objects |
| `posts[].id` | unique string | original comment/tweet ID; Reddit t1_ prefix removed |
| `posts[].text` | string | original usable body/full_text, excluding deleted/removed/empty posts |
| `posts[].parent_id` | post ID or `SOURCE` | actual reply/repost parent; missing parents/cycles are repaired and counted |
| `posts[].pagerank_score` | finite number | PageRank of observed news/reply/authorship/image graph |
| `posts[].user_profile` | dict | available profile fields; missing counts null, neutral trust 0.5 |
| `images` | **list of dictionaries, not strings** | references to existing image files |
| `images[].path` | local path resolved relative to `PROJECT_ROOT` | paths use `/`; images are not copied |
| `images[].clip_score` | number used for ranking | 0.0 with `clip_score_source=not_computed`; no false claim of CLIP inference |
| `evidence_subset.fake_agent_paths` | list of paths (lists of string IDs) | empty at cleaning stage |
| `evidence_subset.real_agent_paths` | list of paths (lists of string IDs) | empty at cleaning stage |

The production scripts never create hypothesis paths from labels. Later the
reasoner selects posts/images and reconstructs paths beginning at `id`.
It currently saves separate shard dictionaries; another integration step is
needed to inject those outputs into the news JSON read by the dataset loader.

Minimal structure (illustrative placeholders, not training data):

```json
{
  "id": "fakeddit-abc123",
  "source": "fakeddit",
  "title": "Observed headline",
  "text": "",
  "label": "real",
  "posts": [
    {
      "id": "comment123",
      "text": "Observed comment",
      "parent_id": "SOURCE",
      "pagerank_score": 0.15,
      "user_profile": {
        "id": "observed_author",
        "followers_count": null,
        "friends_count": null,
        "verified": false,
        "history_trust_score": 0.5
      }
    }
  ],
  "images": [
    {
      "path": "../data/Fakeddit/images_streamed/public_image_set/abc123.jpg",
      "available": true,
      "pagerank_score": 0.15,
      "clip_score": 0.0,
      "clip_score_source": "not_computed"
    }
  ],
  "evidence_subset": {
    "fake_agent_paths": [],
    "real_agent_paths": []
  }
}
```

The numeric PageRank values in this illustration are placeholders; the scripts
compute them. Production defaults require at least **four distinct usable
posts**, so this one-post illustration is not an eligible training sample.

## Filtering and splits

The DSR paper states a more-than-three-post filter and seed 3407. Its selected
IDs, complete validation split, topic settings and historical trust computation
are unavailable. Its Fakeddit table contains a balanced subset, not the whole
official corpus. The scripts do not claim to reconstruct that subset.

- Fakeddit defaults to the official TSV train/validate/test boundaries. `val`
  is written, but original train.py does not use it: it halves `test` internally.
- `--split-mode seeded` instead uses a documented class-stratified 70/30
  substitute with seed 3407; this is not the original ID split.
- FakeNewsNet uses that same documented 70/30 substitute by default.
- Existing output datasets are refused to prevent stale files or split mixing.
- Optional candidate limits are smoke tests, not representative sampling.

## Limits of the graph adapter

Stored edges come from observed reply, repost, author and article-image links.
PageRank uses an undirected projection (damping 0.85), explicitly an adapter
choice. Full LDA topic nodes, user-follow edges, image-content similarities,
and measured user credibility are not reconstructed. No missing relation is
fabricated. Fakeddit comment timestamps are absent: input order is preserved
before PageRank ranking, without claiming chronological ordering.
