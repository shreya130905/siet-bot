import csv
import io
import json
import os
import sqlite3
import time
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import college_bot as bot

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:
    ChatGoogleGenerativeAI = None

bot.init()

app = FastAPI(title="SIET College Assistant (unofficial student project)")
lock = Lock()
sessions = {}
ADMIN_KEY = os.environ.get("ADMIN_KEY", "change-me")
REFUSAL_START = "This isn't in the official college documents"
EVAL_FILE = "eval/questions.json"


def get_llm():
    llm = getattr(bot, "llm", None)
    if llm is None and ChatGoogleGenerativeAI is not None:
        llm = ChatGoogleGenerativeAI(
            model="gemini-3.1-flash-lite",
            google_api_key=os.environ["GOOGLE_API_KEY"],
            temperature=0,
        )
    return llm


def feedback_db():
    c = sqlite3.connect("feedback.db")
    c.execute("""CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        question TEXT, answer TEXT, rating TEXT)""")
    return c


def logs_db():
    c = sqlite3.connect("logs.db")
    c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS queries (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        question TEXT, answer TEXT, used TEXT,
        refusal INTEGER, latency_ms INTEGER)""")
    return c


def check_key(key: str):
    if key != ADMIN_KEY:
        raise HTTPException(401, "Wrong admin key")


class Question(BaseModel):
    session_id: str
    question: str


class FeedbackIn(BaseModel):
    question: str
    answer: str
    rating: str  # "up", "down" ya "none"


class FollowUpIn(BaseModel):
    question: str
    answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/admin")
def admin_page():
    return FileResponse("static/admin.html")


@app.get("/eval")
def eval_page():
    return FileResponse("static/eval.html")


@app.post("/ask")
def ask_endpoint(body: Question):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    history = sessions.setdefault(body.session_id, [])
    start = time.time()
    with lock:
        answer, sources = bot.ask(body.question, history)
    latency = int((time.time() - start) * 1000)

    if any(s.get("label", "").startswith("Table query") for s in sources):
        used = "SQL"
    elif sources:
        used = "Documents"
    else:
        used = "None"
    refusal = int(answer.startswith(REFUSAL_START))

    with logs_db() as c:
        c.execute("INSERT INTO queries (question, answer, used, refusal, latency_ms) VALUES (?, ?, ?, ?, ?)",
                  (body.question, answer, used, refusal, latency))

    return {"answer": answer, "sources": sources}


@app.post("/clear/{session_id}")
def clear(session_id: str):
    sessions.pop(session_id, None)
    return {"status": "cleared"}


@app.post("/feedback")
def feedback(f: FeedbackIn):
    if f.rating not in ("up", "down", "none"):
        raise HTTPException(400, "rating must be up, down or none")
    with feedback_db() as c:
        c.execute("INSERT INTO feedback (question, answer, rating) VALUES (?, ?, ?)",
                  (f.question, f.answer, f.rating))
    return {"ok": True}


@app.post("/followups")
def followups(f: FollowUpIn):
    prompt = (
        "A student asked a question about SIET college and got this answer.\n"
        "Suggest 3 short follow-up questions the student might ask next.\n"
        "Reply with only the questions, one per line, no numbering, no extra text.\n\n"
        f"Question: {f.question}\nAnswer: {f.answer[:1500]}"
    )
    try:
        llm = get_llm()
        out = llm.invoke(prompt).content
        if isinstance(out, list):
            out = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in out)
        out = str(out)
    except Exception as e:
        print("followups error:", e)
        return {"items": []}

    items = [line.strip().lstrip("-*•0123456789.) ").strip() for line in out.splitlines()]
    return {"items": [t for t in items if t][:3]}


@app.post("/admin/evaluate")
def admin_evaluate(key: str, runs: int = 3):
    check_key(key)
    runs = max(1, min(runs, 5))
    with open(EVAL_FILE, encoding="utf-8") as f:
        items = json.load(f)

    norm = lambda s: s.replace(",", "").lower()
    results = []

    for it in items:
        run_passes = 0
        first_answer = ""
        for n in range(runs):
            with lock:
                try:
                    answer, _ = bot.ask(it["question"], [])
                except Exception as e:
                    answer = "ERROR: " + str(e)
            if n == 0:
                first_answer = answer

            if it.get("expect_refusal"):
                ok = REFUSAL_START in answer
            else:
                ok = all(norm(k) in norm(answer) for k in it.get("expect", []))
            run_passes += int(ok)

        results.append({
            "question": it["question"],
            "category": it.get("category", "other"),
            "passed_runs": run_passes,
            "runs": runs,
            "pass_rate": round(100 * run_passes / runs, 1),
            "answer": first_answer,
        })

    cats = {}
    for r in results:
        c = cats.setdefault(r["category"], {"runs": 0, "passed": 0})
        c["runs"] += r["runs"]
        c["passed"] += r["passed_runs"]

    total_runs = sum(r["runs"] for r in results)
    total_pass = sum(r["passed_runs"] for r in results)

    return {
        "questions": len(results),
        "runs_per_question": runs,
        "total_runs": total_runs,
        "passed": total_pass,
        "accuracy": round(100 * total_pass / total_runs, 1) if total_runs else 0,
        "categories": [
            {"category": k, "runs": v["runs"], "passed": v["passed"],
             "accuracy": round(100 * v["passed"] / v["runs"], 1)}
            for k, v in cats.items()
        ],
        "results": results,
    }


@app.get("/admin/stats")
def admin_stats(key: str):
    check_key(key)
    with logs_db() as c:
        total, refusals, avg_ms = c.execute(
            "SELECT COUNT(*), COALESCE(SUM(refusal), 0), COALESCE(AVG(latency_ms), 0) FROM queries"
        ).fetchone()
        used = [dict(r) for r in c.execute("SELECT used, COUNT(*) AS n FROM queries GROUP BY used")]
        top = [dict(r) for r in c.execute(
            "SELECT question, COUNT(*) AS n FROM queries GROUP BY question ORDER BY n DESC LIMIT 10")]
        recent = [dict(r) for r in c.execute(
            "SELECT created_at, question, used, refusal, latency_ms FROM queries ORDER BY id DESC LIMIT 15")]

    with feedback_db() as c:
        fb_rows = c.execute("""
            SELECT rating, COUNT(*) FROM feedback f
            WHERE id = (SELECT MAX(id) FROM feedback g WHERE g.question = f.question AND g.answer = f.answer)
            GROUP BY rating""").fetchall()
    fb = {"up": 0, "down": 0}
    for rating, n in fb_rows:
        if rating in fb:
            fb[rating] = n

    return {
        "total": total,
        "refusals": refusals,
        "refusal_rate": round(100 * refusals / total, 1) if total else 0,
        "avg_ms": round(avg_ms),
        "used": used,
        "top": top,
        "recent": recent,
        "feedback": fb,
    }


@app.get("/admin/feedback.csv")
def admin_feedback_csv(key: str):
    check_key(key)
    with feedback_db() as c:
        rows = c.execute("SELECT id, created_at, question, answer, rating FROM feedback ORDER BY id").fetchall()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "created_at", "question", "answer", "rating"])
    writer.writerows(rows)
    return Response(
        buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=feedback.csv"},
    )