"""Lightweight information graph: entities extracted per chunk, linked by co-occurrence."""
import re
from itertools import combinations
from . import store

STOP = {"The", "This", "That", "These", "Those", "And", "But", "For", "With", "From", "Our", "We",
        "It", "In", "On", "At", "If", "As", "A", "An", "Of", "To", "By", "Is", "Are", "Page", "Sheet",
        "What", "Who", "When", "Where", "Why", "How", "Which", "Please", "Tell", "Me", "Does", "Do", "Did"}

PATTERNS = [
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")),
    ("money", re.compile(r"(?:[$€£₹]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:k|m|bn|million|billion|crore|lakh))?)", re.I)),
    ("date", re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2},? \d{4}|Q[1-4] \d{4}|FY ?\d{2,4})\b")),
    ("acronym", re.compile(r"\b[A-Z]{2,6}\b")),
    ("name", re.compile(r"\b[A-Z][a-zA-Z&.-]+(?:\s+[A-Z][a-zA-Z&.-]+){0,3}\b")),
]


def extract_entities(text: str) -> list[tuple[str, str]]:
    found = {}
    for kind, pat in PATTERNS:
        for m in pat.findall(text):
            name = m.strip(" .,")
            if kind == "name":
                words = [w for w in name.split() if w not in STOP]
                name = " ".join(words)
                if len(name) < 3:
                    continue
            key = name.lower()
            if key not in found:
                found[key] = (name, kind)
    return list(found.values())[:40]


def index_chunk(chunk_id: int, text: str):
    ents = extract_entities(text)
    ids = []
    for name, kind in ents:
        store.x("INSERT OR IGNORE INTO entities(name, kind) VALUES(?,?)", (name.lower(), kind))
        eid = store.q("SELECT id FROM entities WHERE name=?", (name.lower(),), one=True)["id"]
        ids.append(eid)
    store.xmany("INSERT INTO mentions(entity_id, chunk_id) VALUES(?,?)", [(e, chunk_id) for e in ids])
    pairs = [(min(a, b), max(a, b)) for a, b in combinations(set(ids[:20]), 2)]
    store.xmany("INSERT INTO edges(a,b,weight) VALUES(?,?,1) ON CONFLICT(a,b) DO UPDATE SET weight=weight+1", pairs)


def related_chunks(query: str, limit: int = 8) -> dict[int, float]:
    """Find chunks via entities in the query plus their 1-hop graph neighbours."""
    names = [n.lower() for n, _ in extract_entities(query)]
    # also match single query words against entity names
    names += [w.lower() for w in re.findall(r"[A-Za-z]{4,}", query)]
    if not names:
        return {}
    ph = ",".join("?" * len(names))
    seeds = [r["id"] for r in store.q(f"SELECT id FROM entities WHERE name IN ({ph})", names)]
    if not seeds:
        return {}
    sp = ",".join("?" * len(seeds))
    neigh = store.q(f"""SELECT CASE WHEN a IN ({sp}) THEN b ELSE a END AS n, weight FROM edges
                       WHERE a IN ({sp}) OR b IN ({sp}) ORDER BY weight DESC LIMIT 15""", seeds * 3)
    weights = {s: 1.0 for s in seeds}
    for r in neigh:
        weights.setdefault(r["n"], 0.3)
    ep = ",".join("?" * len(weights))
    scores: dict[int, float] = {}
    for r in store.q(f"SELECT entity_id, chunk_id FROM mentions WHERE entity_id IN ({ep})", list(weights)):
        scores[r["chunk_id"]] = scores.get(r["chunk_id"], 0) + weights[r["entity_id"]]
    return dict(sorted(scores.items(), key=lambda kv: -kv[1])[:limit])


def graph_snapshot(limit: int = 60):
    edges = store.q("SELECT a,b,weight FROM edges ORDER BY weight DESC LIMIT ?", (limit,))
    ids = {e["a"] for e in edges} | {e["b"] for e in edges}
    nodes = []
    if ids:
        ph = ",".join("?" * len(ids))
        nodes = [dict(r) for r in store.q(f"SELECT id,name,kind FROM entities WHERE id IN ({ph})", list(ids))]
    return {"nodes": nodes, "edges": [dict(e) for e in edges]}
