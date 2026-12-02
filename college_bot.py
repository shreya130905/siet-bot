import os, shutil, sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

DATA_DIR = os.environ.get("DATA_DIR", "./data")
DB_PATH = f"{DATA_DIR}/college.db"
CHROMA_DIR = os.environ.get("CHROMA_DIR", "./chroma")
HISTORY_TURNS = 3
REFUSAL = "This isn't in the official college documents I have. Please contact the college office."

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    google_api_key=os.environ["GOOGLE_API_KEY"],
    temperature=0,
)


TABLE_NOTES = {
    "fees": "Fee per program and component. program is B.Tech or M.Tech. Amounts in rupees.",
    "timetable_7th_sem": "CSE AI/ML 7th semester weekly timetable. day is Monday to Friday only. Break rows have subject 'Break'.",
    "teaching_staff": "Teacher profiles. 'qualification' is the teacher's academic degree. It does NOT say which subjects the teacher can teach.",
}

CHROMA_R = None
BM25_R = None
SOURCES = []


# ---------- Text index (PDF + TXT) ----------

def load_text_docs():
    docs = []
    for root, _, files in os.walk(DATA_DIR):
        folder = os.path.basename(root)
        if folder == "syllabus_tables":
            continue
        for file in files:
            path = os.path.join(root, file)
            name = file.lower()
            if name.endswith(".pdf"):
                pages = PyPDFLoader(path).load()
                for p in pages:
                    p.metadata.update({"source_file": file, "category": folder})
                docs.extend(pages)
            elif name.endswith(".txt"):
                with open(path, encoding="utf-8") as f:
                    docs.append(Document(page_content=f.read(),
                                         metadata={"source_file": file, "category": folder}))
    return docs


def init():
    
    global CHROMA_R, BM25_R
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(load_text_docs())
    shutil.rmtree(CHROMA_DIR, ignore_errors=True)
    vectordb = Chroma.from_documents(
        chunks, embeddings,
        persist_directory=CHROMA_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )
    CHROMA_R = vectordb.as_retriever(search_kwargs={"k": 4})
    BM25_R = BM25Retriever.from_documents(chunks, k=4)
    print(f"Text index ready: {len(chunks)} chunks")


def hybrid_search(query, top_k=4):
    scores, docs = {}, {}
    for retriever, weight in [(CHROMA_R, 0.7), (BM25_R, 0.3)]:
        for rank, d in enumerate(retriever.invoke(query)):
            key = d.page_content[:200]
            docs[key] = d
            scores[key] = scores.get(key, 0) + weight / (rank + 1)
    ranked = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [docs[key] for key in ranked]


# ---------- SQL ----------

def schema_text():
    conn = sqlite3.connect(DB_PATH)
    names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    lines = []
    for t in names:
        cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')]
        lines.append(f"- {t}: columns {', '.join(cols)}. {TABLE_NOTES.get(t, '')}")
    conn.close()
    return "\n".join(lines)


def run_sql(query):
    q = query.strip().rstrip(";")
    if not q.upper().startswith("SELECT") or ";" in q:
        return "ERROR: only one SELECT query is allowed."
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)  # read-only
    try:
        df = pd.read_sql(q, conn)
    except Exception as e:
        return f"ERROR: {e}"
    finally:
        conn.close()
    text = df.head(50).to_string(index=False)
    if len(df) > 50:
        text += f"\n({len(df)} rows total, showing 50)"
    return text


# ---------- Tools ----------

@tool
def sql_query(query: str) -> str:
    """Run one read-only SQLite SELECT query on the college tables. Use for counts, filters, lists, fees, timetable, staff, contacts, dates, calendar."""
    result = run_sql(query)
    SOURCES.append({"label": f"Table query: {query}", "snippet": result[:200]})
    return f"[{len(SOURCES)}]\n{result}"


@tool
def document_search(query: str) -> str:
    """Search the college text documents (PDFs and text files: history, vision, mission, syllabus text, notices). Use for descriptions and anything not in the tables."""
    parts = []
    for d in hybrid_search(query):
        source = d.metadata.get("source_file")
        if not source:
            continue
        where = source
        if d.metadata.get("page") is not None:
            where += f", page {d.metadata['page'] + 1}"
        SOURCES.append({"label": where, "snippet": d.page_content[:200]})
        parts.append(f"[{len(SOURCES)}] ({where})\n{d.page_content}")
    return "\n\n".join(parts) or "No matching text found."


TOOLS = {"sql_query": sql_query, "document_search": document_search}
llm_with_tools = llm.bind_tools(list(TOOLS.values()))


# ---------- Agent ----------

def system_prompt():
    today = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y")
    return f"""You answer questions about the college. Use only the tool results.

Tables:
{schema_text()}

Rules:
- Counts, filters, lists, fees, timetable, staff, contacts: use sql_query.
- Exam dates, datesheets, academic calendar, events, descriptions, history, vision, text from documents: use document_search.
- If sql_query returns no rows for a date question, still call document_search before you refuse.
- Only state facts that appear in the tool results. Never infer a fact from a related one.
- Answer only the question asked. Don't list extra records.
- A teacher's degree is not proof that they can teach a subject.
- Put the citation number [n] after each fact, using the numbers the tools return.
- For 'today', 'tomorrow' or weekday questions, today's date is {today}.
- If the results don't answer the question, say what they do show, then say: "{REFUSAL}"
- For greetings or small talk, reply briefly and friendly, and say you can answer questions about the college. Don't use the refusal sentence for these. 
- Answer in the same language as the user's question (English, Hindi, or Hinglish). Keep names, codes, and numbers exactly as written in the documents.
- Keep the refusal sentence exactly in English, even when answering in another language.
- When the answer has several items with values (fees, timetable, staff, lists of records), always format them as a markdown table with a header row.
"""



def ask(question, history, max_steps=4):
    """history: (question, answer) tuples ki list, ek session ki. Ye function ise update karta hai."""
    SOURCES.clear()
    msgs = [SystemMessage(content=system_prompt())]
    for q, a in history[-HISTORY_TURNS:]:
        msgs += [HumanMessage(content=q), AIMessage(content=a)]
    msgs.append(HumanMessage(content=question))

    answer = None
    for _ in range(max_steps):
        resp = llm_with_tools.invoke(msgs)
        msgs.append(resp)
        if not resp.tool_calls:
            answer = resp.text
            break
        for call in resp.tool_calls:
            result = TOOLS[call["name"]].invoke(call["args"])
            msgs.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    if answer is None:
        msgs.append(HumanMessage(content="Stop searching. Answer now using only the results above. If they don't answer the question, say so."))
        answer = llm.invoke(msgs).text

    history.append((question, answer))
    return answer, list(SOURCES)