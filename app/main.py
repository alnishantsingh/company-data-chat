from pathlib import Path

import hashlib
import hmac
import os

from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Form
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, JSONResponse
from pydantic import BaseModel

from . import rag, store, graph  # rag imports llm, which loads .env
from .parsers import extract_text

app = FastAPI(title="Company Data Chat")
STATIC = Path(__file__).parent / "static"

# ---- optional password protection: set APP_PASSWORD to enable ----
APP_PASSWORD = os.getenv("APP_PASSWORD", "")
TOKEN = hmac.new(APP_PASSWORD.encode(), b"company-data-chat", hashlib.sha256).hexdigest()

LOGIN_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sign in</title><style>body{font:15px system-ui,sans-serif;background:#f6f7f9;display:grid;place-items:center;height:100vh;margin:0}
form{background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:28px;width:300px}h1{font-size:18px;margin:0 0 16px}
input{width:100%;padding:10px;border:1px solid #e5e7eb;border-radius:8px;font:inherit;box-sizing:border-box}
button{margin-top:12px;width:100%;padding:10px;border:0;border-radius:8px;background:#2f5bea;color:#fff;font:inherit;cursor:pointer}
p{color:#b91c1c;font-size:13px}</style></head><body><form method="post" action="/login"><h1>Company Data Chat</h1>
<input type="password" name="password" placeholder="Password" autofocus>%ERR%<button>Sign in</button></form></body></html>"""


@app.middleware("http")
async def require_login(request: Request, call_next):
    if not APP_PASSWORD or request.url.path == "/login":
        return await call_next(request)
    if hmac.compare_digest(request.cookies.get("auth", ""), TOKEN):
        return await call_next(request)
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": "not signed in"}, status_code=401)
    return RedirectResponse("/login")


@app.get("/login")
def login_page():
    return HTMLResponse(LOGIN_PAGE.replace("%ERR%", ""))


@app.post("/login")
def login(request: Request, password: str = Form("")):
    if not APP_PASSWORD or hmac.compare_digest(password, APP_PASSWORD):
        r = RedirectResponse("/", status_code=303)
        r.set_cookie("auth", TOKEN, httponly=True, samesite="lax", max_age=7 * 86400,
                     secure=request.url.scheme == "https")
        return r
    return HTMLResponse(LOGIN_PAGE.replace("%ERR%", "<p>Wrong password.</p>"), status_code=401)


class Ask(BaseModel):
    question: str
    session: str = "default"


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    out = []
    for f in files:
        data = await f.read()
        try:
            text = extract_text(f.filename, data)
        except Exception as e:
            out.append({"file": f.filename, "error": str(e)})
            continue
        if not text.strip():
            out.append({"file": f.filename, "error": "no text found"})
            continue
        out.append({"file": f.filename, "chunks": rag.add_document(f.filename, text)})
    return out


@app.get("/api/documents")
def documents():
    return [dict(r) for r in store.q(
        "SELECT d.id, d.name, d.added, COUNT(c.id) AS chunks FROM documents d LEFT JOIN chunks c ON c.doc_id=d.id GROUP BY d.id ORDER BY d.id DESC")]


@app.delete("/api/documents/{doc_id}")
def delete(doc_id: int):
    rag.delete_document(doc_id)
    return {"ok": True}


@app.post("/api/ask")
def ask(body: Ask):
    if not body.question.strip():
        raise HTTPException(400, "empty question")
    return rag.ask(body.question.strip(), body.session)


@app.get("/api/graph")
def get_graph():
    return graph.graph_snapshot()


@app.get("/api/memory/{session}")
def memory(session: str):
    return rag.history(session, 50)


@app.delete("/api/memory/{session}")
def clear_memory(session: str):
    store.x("DELETE FROM messages WHERE session=?", (session,))
    return {"ok": True}
