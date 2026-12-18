import asyncio
import hashlib
import re
import io
import sqlite3
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from text_to_sql_gemini import api_key_available, question_to_sql, results_to_text

st.set_page_config(page_title="SQLite Query Studio", page_icon="🗃️", layout="wide")
st.title("🗃️ SQLite Query Studio")
st.caption("Upload a SQLite database, inspect its schema, run read-only SQL, and reuse query history.")

MAX_RESULTS = 1000
MAX_HISTORY = 50
QUERY_TIMEOUT_SECONDS = 15

for key, default in {
    "db_path": None,
    "db_digest": None,
    "db_name": None,
    "history": [],
    "sql_editor": "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name;",
    "last_result": None,
    "last_ai": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

def connect_readonly():
    """Open the uploaded snapshot without allowing SQLite to write to it."""
    uri = Path(st.session_state.db_path).resolve().as_uri() + "?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn

def get_schema():
    with connect_readonly() as conn:
        tables = conn.execute("""
            SELECT name, type FROM sqlite_master
            WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'
            ORDER BY type, name
        """).fetchall()
        result = []
        for name, kind in tables:
            safe_name = '"' + name.replace('"', '""') + '"'
            columns = conn.execute(f"PRAGMA table_info({safe_name})").fetchall()
            result.append((name, kind, [f"{col[1]} ({col[2] or 'unknown'})" for col in columns]))
        return result

def normalize_query(sql):
    """Translate familiar database-inspection commands into SQLite SQL."""
    clean = sql.strip().rstrip(";").strip()
    if re.fullmatch(r"SHOW\s+TABLES", clean, flags=re.I):
        return "SELECT name AS table_name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    if re.fullmatch(r"SHOW\s+VIEWS", clean, flags=re.I):
        return "SELECT name AS view_name FROM sqlite_master WHERE type='view' ORDER BY name"
    match = re.fullmatch(r"(?:SHOW\s+COLUMNS\s+FROM|DESCRIBE|DESC)\s+([A-Za-z_][A-Za-z0-9_]*)", clean, flags=re.I)
    if match:
        table = match.group(1)
        return f"PRAGMA table_info(\"{table}\")"
    # Permit a small set of read-only PRAGMA inspection operations.
    match = re.fullmatch(r"PRAGMA\s+(table_info|table_xinfo|index_list|foreign_key_list)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", clean, flags=re.I)
    if match:
        return f'PRAGMA {match.group(1).lower()}("{match.group(2)}")'
    if re.fullmatch(r"PRAGMA\s+(database_list|table_list|compile_options)", clean, flags=re.I):
        return clean
    first_word = clean.lstrip(" \t\r\n(").split(None, 1)[0].upper() if clean else ""
    if first_word not in {"SELECT", "WITH", "EXPLAIN"}:
        raise ValueError("Supported: SELECT, WITH, EXPLAIN, SHOW TABLES/VIEWS/COLUMNS, DESCRIBE, DESC, and selected read-only PRAGMAs.")
    return clean

def run_query(sql):
    executable_sql = normalize_query(sql)
    started = time.monotonic()
    with connect_readonly() as conn:
        def stop_long_query():
            return int(time.monotonic() - started > QUERY_TIMEOUT_SECONDS)
        conn.set_progress_handler(stop_long_query, 10000)
        try:
            cursor = conn.execute(executable_sql)
            columns = [description[0] for description in (cursor.description or [])]
            records = cursor.fetchmany(MAX_RESULTS + 1)
        finally:
            conn.set_progress_handler(None, 0)
    truncated = len(records) > MAX_RESULTS
    frame = pd.DataFrame.from_records(records[:MAX_RESULTS], columns=columns)
    return frame, truncated, time.monotonic() - started

def load_from_history(sql):
    st.session_state.sql_editor = sql

with st.sidebar:
    st.header("Database")
    uploaded = st.file_uploader(
        "Upload SQLite file", type=["db", "sqlite", "sqlite3", "db3", "s3db"],
        help="Upload a self-contained SQLite database file. WAL sidecar files are not supported."
    )
    if uploaded is not None:
        data = uploaded.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        if digest != st.session_state.db_digest:
            if not data.startswith(b"SQLite format 3\x00"):
                st.error("This does not appear to be a SQLite 3 database.")
            else:
                old_path = st.session_state.db_path
                with tempfile.NamedTemporaryFile(prefix="sqlite_studio_", suffix=".db", delete=False) as f:
                    f.write(data)
                    new_path = f.name
                st.session_state.db_path = new_path
                st.session_state.db_digest = digest
                st.session_state.db_name = uploaded.name
                st.session_state.last_result = None
                st.session_state.last_ai = None
                if old_path:
                    Path(old_path).unlink(missing_ok=True)
        else:
            st.session_state.db_name = uploaded.name
    if st.session_state.db_path:
        st.success(f"Loaded: {st.session_state.db_name}")
        st.caption("Queries run against a read-only temporary snapshot.")
    st.divider()
    st.header("Schema explorer")
    if st.session_state.db_path:
        try:
            schema = get_schema()
            if not schema:
                st.info("No user tables or views found.")
            for name, kind, cols in schema:
                with st.expander(f"{kind.title()}: {name}"):
                    for col in cols:
                        st.code(col, language=None)
        except sqlite3.Error as exc:
            st.error(f"Cannot inspect database: {exc}")
    else:
        st.info("Upload a database to view tables and columns.")

st.subheader("Ask the employee database")
st.caption("Ask a question in plain English. Gemini generates SQLite SQL, the app executes it read-only, and Gemini explains the actual results.")
with st.form("ask_database_form"):
    question = st.text_input("Your question", placeholder="How many employees are in each department?")
    ask = st.form_submit_button("Ask database", disabled=not bool(st.session_state.db_path))

if ask:
    st.session_state.last_ai = None
    if not question.strip():
        st.warning("Please enter a question.")
    elif not api_key_available():
        st.error("Set GOOGLE_GEMINI_API_KEY in your environment before launching Streamlit. Do not put the key in the source code.")
    else:
        try:
            with st.spinner("Generating SQL and checking the database..."):
                schema = get_schema()
                schema_lines = [f"{kind} {name}: " + ", ".join(cols)
                                for name, kind, cols in schema]
                schema_text = "\n".join(schema_lines)
                if len(schema_text) > 20000:
                    raise ValueError("Database schema is too large for this demo (over 20,000 characters). Narrow the schema first.")
                generated_sql, note = asyncio.run(question_to_sql(question, schema_text))
                if not generated_sql:
                    st.session_state.last_ai = {"question": question, "answer": note or "The schema does not contain enough information.", "sql": ""}
                else:
                    # Validate and execute through the SAME read-only SQL path as the manual editor.
                    if generated_sql.strip().split(None, 1)[0].upper() not in {"SELECT", "WITH"}:
                        raise ValueError("Generated SQL is not a SELECT/CTE query; execution blocked.")
                    df, truncated, seconds = run_query(generated_sql)
                    answer = asyncio.run(results_to_text(
                        question, generated_sql, list(df.columns),
                        df.head(30).itertuples(index=False, name=None), len(df), truncated
                    ))
                    st.session_state.last_ai = {"question": question, "answer": answer, "sql": generated_sql}
                    st.session_state.last_result = (df, truncated, seconds)
                    st.session_state.history.insert(0, {
                        "sql": generated_sql, "database": st.session_state.db_name,
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "status": "AI success", "outcome": f"{len(df)} rows",
                    })
                    st.session_state.history = st.session_state.history[:MAX_HISTORY]
        except Exception as exc:
            st.error(f"Could not answer the question: {exc}")

if st.session_state.last_ai:
    st.markdown("#### Answer")
    st.write(st.session_state.last_ai["answer"])
    if st.session_state.last_ai["sql"]:
        st.markdown("#### Generated SQL")
        st.code(st.session_state.last_ai["sql"], language="sql")

st.divider()
st.subheader("SQL editor")
st.text_area("SQL query", key="sql_editor", height=170,
             help="Supports SELECT, SHOW TABLES, SHOW VIEWS, SHOW COLUMNS FROM, DESCRIBE, and read-only PRAGMA. One statement at a time.")
run = st.button("▶ Run query", type="primary", disabled=not bool(st.session_state.db_path))

if run:
    st.session_state.last_ai = None
    sql = st.session_state.sql_editor.strip()
    if not sql:
        st.warning("Enter a SQL query first.")
    else:
        try:
            df, truncated, seconds = run_query(sql)
            st.session_state.last_result = (df, truncated, seconds)
            outcome = f"{len(df)} rows" + (" (limited)" if truncated else "")
            status = "Success"
        except (sqlite3.Error, ValueError, pd.errors.DatabaseError) as exc:
            st.session_state.last_result = None
            outcome = str(exc)
            status = "Error"
        st.session_state.history.insert(0, {
            "sql": sql, "database": st.session_state.db_name,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": status, "outcome": outcome,
        })
        st.session_state.history = st.session_state.history[:MAX_HISTORY]
        if status == "Error":
            st.error(outcome)

if st.session_state.last_result is not None:
    df, truncated, seconds = st.session_state.last_result
    st.subheader("Results")
    st.caption(f"{len(df):,} rows displayed in {seconds:.3f}s" +
               (f" | Result limited to {MAX_RESULTS:,} rows" if truncated else ""))
    st.dataframe(df, use_container_width=True, hide_index=True)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Download displayed rows (CSV)", csv,
                       file_name="sqlite_query_results.csv", mime="text/csv")

st.divider()
st.subheader("Query history")
st.caption(f"Last {MAX_HISTORY} queries in this Streamlit session, including failed queries. "
           "Click Reuse to put a query back into the editor.")
if st.button("Clear history", disabled=not st.session_state.history):
    st.session_state.history = []
    st.rerun()

for index, entry in enumerate(st.session_state.history):
    label = f"{entry['time']} | {entry['database']} | {entry['status']} | {entry['outcome']}"
    with st.expander(label):
        st.code(entry["sql"], language="sql")
        st.button("Reuse query", key=f"reuse_{index}",
                  on_click=load_from_history, args=(entry["sql"],))

st.caption("Security: this app runs queries on a read-only snapshot, not the original file. "
           "History is session-local and disappears when the Streamlit session ends.")