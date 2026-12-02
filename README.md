# SIET College Assistant

An unofficial student project that answers questions about SIET using the college information included in this repository. It combines a read-only SQLite database for structured information with search over PDF and text documents. Answers include source references when available; the assistant is designed to refuse questions it cannot support from its sources.

## What it can answer

- Fees, staff, contacts, programs, timetable, dates, and other structured records from `data/college.db`.
- Information from the college PDFs and text files under `data/`, such as history, vision, mission, notices, and student or committee information.
- Follow-up questions in the browser interface, with English, Hindi, and Hinglish supported by the assistant prompt.

The repository also contains academic calendar, datesheet, timetable, and fee source files under `data/`. Check the database and source documents for the actual records currently available. This is an unofficial project; confirm important information with the college office.

## Requirements

- Python 3.10 or newer.
- A Google Gemini API key. The backend uses `gemini-3.1-flash-lite` through LangChain.
- Internet access on first startup to download the Hugging Face embedding model (`all-MiniLM-L6-v2`), unless it is already cached.

## Setup

From the project directory, install the locked dependencies with `uv`:

```sh
uv sync
```

Create a `.env` file in the project root with your key:

```dotenv
GOOGLE_API_KEY=your_google_api_key
ADMIN_KEY=replace_with_a_private_admin_key
```

`ADMIN_KEY` protects the admin statistics, feedback export, and evaluation endpoints. If omitted, the application currently falls back to `change-me`; set a private value before using those endpoints beyond local development. Do not commit your `.env` file or share its contents.

## Run the web app

Start the FastAPI backend from the project root:

```sh
uv run uvicorn main:app --reload
```

Open <http://127.0.0.1:8000>. The browser interface is served by FastAPI. Other pages are available at `/admin` and `/eval`; the API schema is at `/docs`, and `/health` is a simple health check.

At startup the application reads documents from `DATA_DIR` (default `./data`), creates the text-search indexes, and rebuilds the Chroma index in `CHROMA_DIR` (default `./chroma`). This can take a while the first time, particularly while the embedding model is downloaded. The configured Chroma directory is cleared and recreated during initialization, so point `CHROMA_DIR` only at the index directory intended for this application.

## Data and evaluation

- `data/` contains source PDFs, CSV files, text files, and `college.db`.
- `college_bot.py` indexes PDFs and TXT files for hybrid vector and keyword retrieval. Structured questions are answered from SQLite using a single read-only `SELECT` query.
- `eval/questions.json` contains the evaluation questions and expected answer terms/refusals. The evaluation page runs these against the assistant; it can make multiple Gemini calls per question.
- `feedback.db` and `logs.db` are created/updated by the API to store feedback and query statistics.

The app uses relative paths for its data, index, evaluation file, and static pages. Run it with the project directory as the current working directory. You can override the data and index locations with `DATA_DIR` and `CHROMA_DIR` environment variables.

## API overview

- `POST /ask` — JSON body: `{"session_id":"...","question":"..."}`; returns an answer and its sources.
- `POST /clear/{session_id}` — clears that in-memory conversation history.
- `POST /feedback` — stores a rating (`up`, `down`, or `none`) for an answer.
- `POST /followups` — suggests up to three follow-up questions.
- `GET /admin/stats?key=...`, `GET /admin/feedback.csv?key=...`, and `POST /admin/evaluate?key=...&runs=3` — admin operations requiring the configured `ADMIN_KEY`.

For request/response schemas, see <http://127.0.0.1:8000/docs> while the server is running.
