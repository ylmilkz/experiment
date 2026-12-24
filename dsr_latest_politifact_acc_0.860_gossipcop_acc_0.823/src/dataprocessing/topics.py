import json
import html
import re
from pathlib import Path
from config import RUN, SETTINGS
from utils import records, stable_hash, save_json, output_path, file_hash

EXTRA_STOP_WORDS = frozenset("""
like just really think know yeah yep lol haha hahaha thanks thank
don ve ll re didn doesn isn wasn aren weren wouldn couldn shouldn
im ive dont didnt doesnt isnt wasnt youre theyre thats
http https www com org net jpg jpeg png gif np
reddit subreddit subreddits redditor bot bots
autowikibot imguralbumbot totesmessenger subredditsimmeta karmadecay bleep bloop beep boop
""".split())
NEGATIONS = frozenset(("no", "not", "nor", "never", "without"))

def preprocessing_spec():
    return {"version": "url-bot-fillers-v1", "extra_stop_words": sorted(EXTRA_STOP_WORDS),
            "preserve_negations": sorted(NEGATIONS)}

def topic_stop_words():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return sorted((set(ENGLISH_STOP_WORDS) | EXTRA_STOP_WORDS) - NEGATIONS)

def clean_topic_text(text):
    text = html.unescape(str(text or ""))
    text = re.sub(r"(?im)^.*\[\]\(#footer\).*$", " ", text)
    lines = []
    for line in text.splitlines():
        plain = re.sub(r"[*_^\x60>]", "", line).strip()
        if re.match(r"(?i)^(?:post text-only comments here|on this subreddit top-level comments must contain an original photoshop|this comment, and any comments posted in reply to it|if you want to know the story behind the image|places to \(potentially\) find out more about this image|if you want to have a discussion in this thread)", plain.lstrip("# ")):
            continue
        if "upgrade your" in plain.lower() and "use vowels on this subreddit" in plain.lower():
            continue
        if re.match(r"(?i)^(?:hi,\s*)?i(?: am|'m|’m) (?:a|an) bot\b", plain):
            continue
        if re.search(r"(?i)(?:reddit\.com/r/autowikibot/wiki/|github\.com/AUTplayed/imguralbumbot|reddit\.com/r/apicontraptions/wiki/)", line):
            continue
        if re.match(r"(?i)^this (?:is an automated response|action was performed automatically)\b", plain):
            continue
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"\[([^\]\n]*)\]\((?:[^()\n]|\([^()\n]*\))*\)", r" \1 ", text)
    text = re.sub(r"(?i)\b(?:https?://|www\.|(?:[a-z0-9-]+\.)+(?:com|org|net|io|edu|gov)/)[^\s<>]*", " ", text)
    text = re.sub(r"(?i)(?<!\w)/?[ru]/[A-Za-z0-9_-]+", " ", text)
    return text.lower().strip()

def document(record):
    return "\n".join([record.get("title", ""), record.get("text", "")] + [p.get("text", "") for p in record.get("posts", [])]).strip()

def training_documents(limit=0):
    if RUN.name == "pilot10" and limit != 10:
        raise ValueError("Pilot topic fitting must be limited to ten training samples")
    rows = list(records("train", limit))
    if not rows or (limit and len(rows) != limit):
        raise ValueError("Unexpected topic-fit document count")
    ids = [item["id"] for _, item, _ in rows]
    docs = [document(r) for _, _, r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate topic-fit news")
    return ids, docs

def fit_topics(limit=0):
    import joblib
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.decomposition import LatentDirichletAllocation
    ids, docs = training_documents(limit)
    target = RUN / "topics/model.joblib"
    preprocessing = preprocessing_spec()
    signature = stable_hash({"settings": SETTINGS, "ids": ids, "documents": docs, "limit": limit, "preprocessing": preprocessing})
    report = RUN / "topics/manifest.json"
    if target.exists() and report.exists():
        old = json.loads(report.read_text())
        if old["signature"] != signature or old["model_sha256"] != file_hash(target) or old["documents"] != len(docs):
            raise ValueError("Existing topic model differs")
        return old
    vectorizer = CountVectorizer(preprocessor=clean_topic_text, lowercase=False, stop_words=topic_stop_words(), min_df=2, max_df=0.95, max_features=SETTINGS["lda_max_features"])
    x = vectorizer.fit_transform(docs)
    lda = LatentDirichletAllocation(n_components=SETTINGS["topics"], max_iter=SETTINGS["lda_iterations"], learning_method="batch", random_state=SETTINGS["seed"], n_jobs=2, evaluate_every=-1)
    lda.fit(x)
    words = vectorizer.get_feature_names_out()
    keywords = {str(i): [str(words[j]) for j in weights.argsort()[-SETTINGS["topic_words"]:][::-1]] for i, weights in enumerate(lda.components_)}
    temp = output_path(target.with_suffix(".tmp"))
    joblib.dump({"vectorizer": vectorizer, "lda": lda, "keywords": keywords}, temp)
    temp.replace(target)
    result = {"status": "PASS", "signature": signature, "model_sha256": file_hash(target), "fit_split": "train", "fit_ids_sha256": stable_hash(ids),
              "documents_sha256": stable_hash(docs), "documents": len(docs), "pilot": bool(limit), "vocabulary": len(words), "topics": SETTINGS["topics"], "settings": SETTINGS, "preprocessing": preprocessing}
    save_json(report, result)
    return result

class TopicModel:
    def __init__(self):
        import joblib
        self.meta = json.loads((RUN / "topics/manifest.json").read_text())
        if self.meta["settings"] != SETTINGS or file_hash(RUN / "topics/model.joblib") != self.meta["model_sha256"]:
            raise ValueError("Topic model settings or hash differs")
        if RUN.name == "pilot10" and (self.meta["documents"] != 10 or not self.meta["pilot"]):
            raise ValueError("Pilot topic model was not fitted on exactly ten samples")
        if self.meta.get("preprocessing") is not None and self.meta["preprocessing"] != preprocessing_spec():
            raise ValueError("Topic preprocessing differs; refit in a separate run")
        self.bundle = joblib.load(RUN / "topics/model.joblib")

    def transform(self, texts):
        x = self.bundle["vectorizer"].transform(texts)
        distributions = self.bundle["lda"].transform(x)
        result = []
        for i, weights in enumerate(distributions):
            if x[i].nnz == 0:
                result.append([])
                continue
            selected = [int(j) for j in weights.argsort()[::-1][:SETTINGS["topics_per_text"]] if weights[j] >= SETTINGS["topic_threshold"]]
            result.append([(j, float(weights[j])) for j in selected])
        return result

    def text(self, k):
        return "Topic keywords: " + ", ".join(self.bundle["keywords"][str(k)])
