"""Hybrid retrieval (BM25 + TF-IDF dense-ish + knowledge graph), reranking, grounded answering
with calibrated confidence and an explicit 'No' when the answer is not in the data."""
import json
import math
import os
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import store, graph, llm

TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = set("a an the is are was were be of to in on for and or with what who when where why how which do does did "
                "i me my we our you your it its this that these those at by from as about tell please can could".split())
MIN_CONFIDENCE = float(os.getenv("RAG_MIN_CONFIDENCE", "45"))
MODEL = os.getenv("RAG_MODEL", "claude-sonnet-5-5")


def toks(s):
    return [t for t in TOKEN.findall(s.lower()) if t not in STOPWORDS]


class Index:
    def __init__(self):
        self.rebuild()

    def rebuild(self):
        rows = store.q("SELECT c.id, c.text, d.name FROM chunks c JOIN documents d ON d.id=c.doc_id ORDER BY c.id")
        self.ids = [r["id"] for r in rows]
        self.texts = [r["text"] for r in rows]
        self.sources = [r["name"] for r in rows]
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.tok = [toks(t) for t in self.texts]
        n = len(self.tok) or 1
        self.avgdl = sum(map(len, self.tok)) / n
        df = Counter(w for d in self.tok for w in set(d))
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.tf = [Counter(d) for d in self.tok]
        if self.texts:
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
            self.mat = self.vec.fit_transform(self.texts)
        else:
            self.vec = self.mat = None

    def bm25(self, qt, k1=1.5, b=0.75):
        out = np.zeros(len(self.ids))
        for i, tf in enumerate(self.tf):
            dl = len(self.tok[i])
            s = 0.0
            for w in qt:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
            out[i] = s
        return out

    def search(self, query, k=6):
        if not self.ids:
            return []
        qt = toks(query)
        bm = self.bm25(qt)
        dense = (self.mat @ self.vec.transform([query]).T).toarray().ravel()
        g = graph.related_chunks(query)
        # Reciprocal Rank Fusion across the three retrievers
        fused = np.zeros(len(self.ids))
        for scores in (bm, dense):
            for rank, i in enumerate(np.argsort(-scores)[:30]):
                if scores[i] > 0:
                    fused[i] += 1 / (60 + rank)
        for rank, cid in enumerate(g):
            if cid in self.pos:
                fused[self.pos[cid]] += 0.7 / (60 + rank)
        top = [i for i in np.argsort(-fused)[: k * 2] if fused[i] > 0]
        # Rerank: query-term coverage + dense similarity
        qset = set(qt)
        res = []
        for i in top:
            cov = len(qset & set(self.tok[i])) / max(1, len(qset))
            score = 0.55 * cov + 0.45 * min(1.0, dense[i] / 0.35)
            res.append({"chunk_id": self.ids[i], "source": self.sources[i], "text": self.texts[i],
                        "coverage": round(cov, 3), "dense": round(float(dense[i]), 3),
                        "graph": self.ids[i] in g, "score": round(score, 3)})
        res.sort(key=lambda r: -r["score"])
        return res[:k]


INDEX = Index()


def add_document(name, text):
    from .parsers import chunk_text
    old = store.q("SELECT id FROM documents WHERE name=?", (name,), one=True)
    if old:
        delete_document(old["id"], rebuild=False)
    doc_id = store.x("INSERT INTO documents(name) VALUES(?)", (name,))
    chunks = chunk_text(text)
    for i, c in enumerate(chunks):
        cid = store.x("INSERT INTO chunks(doc_id, idx, text) VALUES(?,?,?)", (doc_id, i, c))
        graph.index_chunk(cid, c)
    INDEX.rebuild()
    return len(chunks)


def delete_document(doc_id, rebuild=True):
    ids = [r["id"] for r in store.q("SELECT id FROM chunks WHERE doc_id=?", (doc_id,))]
    for cid in ids:
        store.x("DELETE FROM mentions WHERE chunk_id=?", (cid,))
    store.x("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
    store.x("DELETE FROM documents WHERE id=?", (doc_id,))
    if rebuild:
        INDEX.rebuild()


# ---------------- memory ----------------
def history(session, n=6):
    rows = store.q("SELECT role, content FROM messages WHERE session=? ORDER BY id DESC LIMIT ?", (session, n))
    return [dict(r) for r in reversed(rows)]


def remember(session, role, content):
    store.x("INSERT INTO messages(session, role, content) VALUES(?,?,?)", (session, role, content))


def contextualize(question, hist):
    """Resolve follow-ups like 'and his salary?' by borrowing terms from the previous user turn."""
    prev = [h["content"] for h in hist if h["role"] == "user"]
    if prev and (len(toks(question)) <= 3 or re.search(r"\b(it|he|she|they|his|her|their|that|this|those)\b", question, re.I)):
        return prev[-1] + " " + question
    return question


# ---------------- answering ----------------
def retrieval_confidence(hits):
    if not hits:
        return 0.0
    best = hits[0]["score"]
    support = sum(1 for h in hits[:4] if h["score"] > 0.35)
    return round(min(100.0, 100 * (0.8 * best + 0.05 * support)), 1)


SYSTEM = """You are a company knowledge assistant. Answer ONLY from the provided CONTEXT passages.
Rules:
- If the context does not contain the answer, set "answerable" to false and the answer to "No, I don't know that based on the uploaded data."
- Never use outside knowledge or guess. Cite passages like [1], [2].
- "confidence" is 0-100: how fully the context supports your answer.
Reply with JSON only: {"answerable": bool, "answer": str, "confidence": number, "citations": [int]}"""


def llm_answer(question, hits, hist, task=None):
    ctx = "\n\n".join(f"[{i+1}] (source: {h['source']})\n{h['text']}" for i, h in enumerate(hits))
    msgs = [{"role": h["role"], "content": h["content"]} for h in hist]
    extra = f"\n\nTASK: {task}" if task else ""
    msgs.append({"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION: {question}{extra}"})
    # merge consecutive same-role messages (API requires alternation)
    merged = []
    for m in msgs:
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] += "\n\n" + m["content"]
        else:
            merged.append(m)
    if merged[0]["role"] != "user":
        merged = merged[1:]
    raw = llm.chat(SYSTEM, merged)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(m.group(0), strict=False)
    except Exception:
        return {"answerable": True, "answer": raw.strip(), "confidence": 60, "citations": []}


def extractive_answer(question, hits):
    """Offline fallback: return the most relevant sentences."""
    qset = set(toks(question))
    definitional = re.match(r"\s*(what|who)\s+(is|are|was|were|does)\b|\s*define\b|\s*meaning\b", question, re.I)
    scored, seen = [], set()
    for i, h in enumerate(hits[:5]):
        # rejoin PDF-wrapped lines (keep table rows / bullets on their own line)
        text = re.sub(r"(?<![.!?:|])\n(?![|+•\-\d]|\s*[A-Z][A-Z ]{3,}\n)", " ", h["text"])
        for s in re.split(r"(?<=[.!?])\s+|\n", text):
            s = s.strip(" |-+\t")
            key = s.lower()
            if len(s) < 25 or key in seen:
                continue
            seen.add(key)
            letters = sum(ch.isalpha() for ch in s) / len(s)
            words = toks(s)
            if letters < 0.6 or s.count("|") >= 2 or len(words) < 4:
                continue  # skip table rows, code fragments and headings
            ov = len(qset & set(words)) / max(1, len(qset))
            if not ov:
                continue
            score = ov + 0.15 * (len(hits) - i) / len(hits)
            if definitional and re.search(r"\b(is|are|means|refers to|represents|defined as|used to)\b", s, re.I):
                score += 0.6
            scored.append((score, ov, s, i + 1))
    scored.sort(key=lambda x: -x[0])
    best = scored[:3]
    if not best:
        return {"answerable": False, "answer": "", "confidence": 0, "citations": []}
    # extractive mode can't verify meaning, so cap its self-rated confidence
    conf = min(70.0, 100 * best[0][1] * (0.9 if definitional and best[0][0] < 1.2 else 1))
    return {"answerable": True, "answer": " ".join(f"{s} [{c}]" for *_, s, c in best),
            "confidence": conf, "citations": sorted({c for *_, c in best})}


NO = "No, I don't know that based on the uploaded data."

SUMMARY_RE = re.compile(r"\b(summar|overview|tl;?dr|key (points|takeaways)|main (points|topics|ideas)|what('s| is) (this|the) (doc|document|file|pdf)|about (this|the) (doc|document|file|pdf))", re.I)
TEACH_RE = re.compile(r"^\s*(teach me( about)?|explain( to me)?|help me (learn|understand)|tutorial (on|for)|guide (to|on)|introduction to|intro to|learn|tell me (all )?about|give me (a|an) (intro|overview) (of|to|on))\s+", re.I)


def detect_intent(q):
    if SUMMARY_RE.search(q):
        return "summary", None
    m = TEACH_RE.match(q)
    if m:
        return "teach", q[m.end():].strip(" ?.") or q
    return "qa", None


def _sentences(text):
    text = re.sub(r"(?<![.!?:|])\n(?![|+•\-\d]|\s*[A-Z][A-Z ]{3,}\n)", " ", text)
    text = re.sub(r"Query OK[^)]*\)|\d+ rows? in set \([^)]*\)|Records: \d+ Duplicates: \d+ Warnings: \d+|mysql>|Example \d+\.\d+", " ", text)
    for s in re.split(r"(?<=[.!?])\s+|\n", text):
        s = s.strip(" |-+\t•>")
        if s.startswith(("CREATE ", "SELECT ", "INSERT ", "ADD ", "ALTER ", "(")):
            continue
        if len(s) < 30 or len(s) > 400 or s.count("|") >= 2:
            continue
        if sum(ch.isalpha() for ch in s) / len(s) < 0.65 or len(toks(s)) < 5:
            continue
        yield s


def _central_sentences(texts, n, boost=None):
    """Pick the n most representative sentences (TF-IDF centrality), returned in original order."""
    sents, seen = [], set()
    for t in texts:
        for s in _sentences(t):
            if s.lower() not in seen:
                seen.add(s.lower())
                sents.append(s)
    if not sents:
        return []
    v = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    try:
        m = v.fit_transform(sents)
    except ValueError:
        return sents[:n]
    centroid = np.asarray(m.mean(axis=0))
    score = (m @ centroid.T).ravel()
    if boost:
        score += np.array([0.15 if re.search(boost, s, re.I) else 0 for s in sents])
    picked, chosen_vecs = [], []
    for i in np.argsort(-score):  # simple MMR-style de-duplication
        if any((m[i] @ c.T).toarray()[0, 0] > 0.5 for c in chosen_vecs):
            continue
        picked.append(i)
        chosen_vecs.append(m[i])
        if len(picked) == n:
            break
    return [sents[i] for i in sorted(picked)]


def _top_topics(doc_ids, n=8):
    ph = ",".join("?" * len(doc_ids))
    rows = store.q(f"""SELECT e.name, COUNT(*) c FROM mentions m JOIN entities e ON e.id=m.entity_id
                       JOIN chunks ch ON ch.id=m.chunk_id WHERE ch.doc_id IN ({ph}) AND e.kind IN ('name','acronym')
                       GROUP BY e.id ORDER BY c DESC LIMIT 40""", doc_ids)
    total = store.q(f"SELECT COUNT(*) c FROM chunks WHERE doc_id IN ({ph})", doc_ids, one=True)["c"]
    out = []
    for r in rows:
        if r["c"] > 0.4 * total or not re.fullmatch(r"[a-z][a-z ]+[a-z]", r["name"]):
            continue  # page headers/footers repeat on every page
        if len(r["name"]) > 3 and not any(r["name"] in o or o in r["name"] for o in out):
            out.append(r["name"])
        if len(out) == n:
            break
    return out


def summarize(question):
    docs = store.q("SELECT id, name FROM documents")
    named = [d for d in docs if Path_stem(d["name"]) in question.lower()]
    docs = named or docs
    if not docs:
        return None
    parts, sources = [], []
    for d in docs[:5]:
        chunks = [r["text"] for r in store.q("SELECT text FROM chunks WHERE doc_id=? ORDER BY idx", (d["id"],))]
        step = max(1, len(chunks) // 24)
        sample = chunks[::step][:24]  # spread across the whole document
        sources += [{"source": d["name"], "text": t} for t in sample[:: max(1, len(sample) // 6)]]
        parts.append((d, sample))
    return parts, sources


def Path_stem(name):
    return name.rsplit(".", 1)[0].lower()


def summary_answer(question, hist):
    res = summarize(question)
    if not res:
        return {"answer": NO, "confidence": 0, "answerable": False, "sources": [], "mode": "summary"}
    parts, sources = res
    if llm.provider():
        try:
            hits = [{"source": d["name"], "text": t} for d, sample in parts for t in sample[::2]]
            r = llm_answer(question, hits, hist, task="Summarize the documents: a 2-3 sentence overview, then the key "
                           "topics as '- ' bullet points. Use only the context.")
            if r.get("answerable"):
                return {"answer": r["answer"], "confidence": float(r.get("confidence", 80)), "answerable": True,
                        "sources": _src(sources), "mode": "llm summary"}
        except Exception as e:
            print("LLM error:", repr(e))
    lines = []
    for d, sample in parts:
        topics = _top_topics([d["id"]])
        lines.append(f"Summary of {d['name']}:")
        if topics:
            lines.append("Main topics: " + ", ".join(topics) + ".")
        lines += ["- " + s for s in _central_sentences(sample, 7, boost=r"\b(is|are|used to|allows|means)\b")]
        lines.append("")
    return {"answer": "\n".join(lines).strip(), "confidence": 70.0, "answerable": True,
            "sources": _src(sources), "mode": "extractive summary"}


def teach_answer(topic, hist, question):
    hits = INDEX.search(topic, k=10)
    r_conf = retrieval_confidence(hits)
    if not hits or r_conf < 15:
        return None
    if llm.provider():
        try:
            r = llm_answer(question, hits, hist, task=f"Teach the user about '{topic}' as a short structured lesson: "
                           "what it is, key concepts as '- ' bullets, and examples from the context. Use only the context.")
            if r.get("answerable"):
                conf = round(0.5 * r_conf + 0.5 * float(r.get("confidence", 0)), 1)
                return {"answer": r["answer"], "confidence": conf, "answerable": True,
                        "sources": _src(hits[:4]), "mode": "llm lesson"}
        except Exception as e:
            print("LLM error:", repr(e))
    texts = [h["text"] for h in hits]
    defs = [s for t in texts[:4] for s in _sentences(t)
            if re.search(r"\b(is|are|means|refers to|stands for|defined as)\b", s, re.I)
            and set(toks(topic)) & set(toks(s))][:3]
    key = _central_sentences(texts, 8, boost=r"\b(is|are|used to|allows|command|statement|clause)\b")
    key = [s for s in key if s not in defs]
    lines = [f"Lesson: {topic}", ""]
    if defs:
        lines += ["What it is:"] + ["- " + s for s in defs] + [""]
    lines += ["Key points:"] + ["- " + s for s in key]
    lines += ["", "Ask a follow-up about any point above to go deeper."]
    return {"answer": "\n".join(lines), "confidence": min(75.0, r_conf), "answerable": True,
            "sources": _src(hits[:4]), "mode": "extractive lesson"}


def _src(hits):
    return [{"source": h["source"], "snippet": h["text"][:300], "score": h.get("score", 0)} for h in hits]


def ask(question, session="default"):
    hist = history(session)
    intent, topic = detect_intent(question)
    out = None
    if intent == "summary":
        out = summary_answer(question, hist)
    elif intent == "teach":
        out = teach_answer(topic, hist, question)
    if out is not None:
        remember(session, "user", question)
        remember(session, "assistant", out["answer"])
        return out
    query = contextualize(question, hist)
    hits = INDEX.search(query)
    r_conf = retrieval_confidence(hits)
    mode = llm.provider() or "extractive"
    if not hits or r_conf < 20:
        out = {"answer": NO, "confidence": r_conf, "answerable": False, "sources": [], "mode": mode}
    else:
        try:
            res = llm_answer(question, hits, hist) if mode != "extractive" else extractive_answer(query, hits)
        except Exception as e:  # network / parse error -> fall back
            res = extractive_answer(query, hits)
            mode = f"extractive (LLM error: {type(e).__name__})"
        # final confidence blends retrieval evidence with the answerer's self-assessment
        conf = round(0.5 * r_conf + 0.5 * float(res.get("confidence", 0)), 1)
        ok = res.get("answerable") and conf >= MIN_CONFIDENCE
        cited = [hits[c - 1] for c in res.get("citations", []) if 0 < c <= len(hits)] or hits[:2]
        out = {"answer": res["answer"] if ok else NO, "confidence": conf, "answerable": bool(ok),
               "sources": [{"source": h["source"], "snippet": h["text"][:300], "score": h["score"]} for h in cited] if ok else [],
               "mode": mode}
    remember(session, "user", question)
    remember(session, "assistant", out["answer"])
    if out["answerable"]:
        store.x("INSERT INTO facts(session, question, answer, confidence) VALUES(?,?,?,?)",
                (session, question, out["answer"], out["confidence"]))
    return out
