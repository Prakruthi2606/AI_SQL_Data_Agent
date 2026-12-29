import io
import os
import re
import sqlite3

import pandas as pd
import plotly.express as px
import streamlit as st
from langchain_groq import ChatGroq

TABLE = "data_table"
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_ANSWER_ROWS = 50
US_STATES = dict(p.split(":") for p in (
    "alabama:AL,alaska:AK,arizona:AZ,arkansas:AR,california:CA,colorado:CO,connecticut:CT,"
    "delaware:DE,district of columbia:DC,florida:FL,georgia:GA,hawaii:HI,idaho:ID,illinois:IL,"
    "indiana:IN,iowa:IA,kansas:KS,kentucky:KY,louisiana:LA,maine:ME,maryland:MD,massachusetts:MA,"
    "michigan:MI,minnesota:MN,mississippi:MS,missouri:MO,montana:MT,nebraska:NE,nevada:NV,"
    "new hampshire:NH,new jersey:NJ,new mexico:NM,new york:NY,north carolina:NC,north dakota:ND,"
    "ohio:OH,oklahoma:OK,oregon:OR,pennsylvania:PA,rhode island:RI,south carolina:SC,"
    "south dakota:SD,tennessee:TN,texas:TX,utah:UT,vermont:VT,virginia:VA,washington:WA,"
    "west virginia:WV,wisconsin:WI,wyoming:WY").split(","))


@st.cache_data
def load_csv(raw: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(raw), encoding="latin-1")
    for col in df.columns:
        if "date" not in col.lower() or pd.api.types.is_numeric_dtype(df[col]):
            continue
        values = df[col].dropna().astype(str)
        if values.empty:
            continue
        if values.str.match(r"\d{4}-").all():
            parsed = pd.to_datetime(df[col], format="ISO8601", errors="coerce")
        else:
            # Try day-first and month-first; keep whichever reads more values
            options = [pd.to_datetime(df[col], dayfirst=d, errors="coerce") for d in (True, False)]
            parsed = max(options, key=lambda s: s.notna().sum())
        if parsed.notna().sum() >= 0.9 * len(values):
            df[col] = parsed.dt.strftime("%Y-%m-%d")
    return df


def read_only(action, *_):
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, 33}  # 33 = recursive
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def run_sql(df, sql):
    conn = sqlite3.connect(":memory:")  # private copy for this request
    try:
        df.to_sql(TABLE, conn, index=False)
        conn.set_authorizer(read_only)  # blocks DELETE, DROP, UPDATE, ATTACH...
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()


def ask(prompt):
    key = os.getenv("GROQ_API_KEY")
    if not key:
        key = st.secrets["GROQ_API_KEY"]
    return ChatGroq(model=MODEL, temperature=0, api_key=key).invoke(prompt).content.strip()


def answer_question(df, question):
    schema = "\n".join(
        f'- "{c}" ({df[c].dtype}), e.g. {df[c].dropna().unique()[:3].tolist()}' for c in df.columns
    )
    prompt = f"""Write one SQLite SELECT query that answers the question.
Table: {TABLE}
Columns:
{schema}
Rules:
- Wrap every column name in double quotes.
- Dates are stored as YYYY-MM-DD text.
- For a map, return the place column (or latitude and longitude) and one number.
- Return only SQL.
Question: {question}"""

    error = ""
    for _ in range(2):  # one retry if the query fails
        sql = re.sub(r"^```(?:sql)?|```$", "", ask(prompt + error)).strip()
        try:
            result = run_sql(df, sql)
            break
        except Exception as e:
            error = f"\nYour previous query:\n{sql}\nfailed with: {e}\nFix it."
    else:
        raise ValueError(f"Could not run a query for that question. Last attempt:\n{sql}")

    shown = result.head(MAX_ANSWER_ROWS)
    note = f"Showing {len(shown)} of {len(result)} rows."
    try:
        answer = ask(
            "Answer briefly using only this result. If rows are cut off, do not claim "
            f"totals or extremes beyond what the query itself computed.\nQuestion: {question}\n"
            f"SQL: {sql}\n{note}\n{shown.to_csv(index=False)}"
        )
    except Exception as e:
        answer = f"(The written answer is unavailable: {e})"
    return sql, result, answer


def find_column(df, *names):
    return next((c for c in df.columns if c.lower() in names), None)


def make_map(df, value):
    lat = find_column(df, "latitude", "lat")
    lon = find_column(df, "longitude", "lon", "lng")
    if lat and lon:
        return px.scatter_geo(df, lat=lat, lon=lon, hover_data=list(df.columns))
    country = find_column(df, "country", "country name")
    if country and value:
        return px.choropleth(df, locations=country, locationmode="country names", color=value)
    state = find_column(df, "state")
    if state and value:
        codes = df[state].astype(str).str.lower().map(US_STATES)
        if codes.notna().any():
            return px.choropleth(df.assign(code=codes), locations="code", locationmode="USA-states",
                                 color=value, hover_name=state, scope="usa")
    return None


def show_chart(result, question):
    if result.empty or result.shape[1] < 2:
        return
    lat_lon = {"latitude", "lat", "longitude", "lon", "lng"}
    numbers = [c for c in result.select_dtypes("number").columns if c.lower() not in lat_lon]
    options = ["Bar", "Line", "Scatter", "Pie", "Map", "None"]
    words = question.lower()
    default = next((o for o in options[:5] if re.search(rf"\b{o.lower()}\b", words)), None)
    if default is None:
        first = result.columns[0].lower()
        if any(w in first for w in ("date", "year", "month")):
            default = "Line"
        else:
            default = "Bar" if numbers else "None"

    st.subheader("📈 Visualization")
    kind = st.selectbox("Chart type", options, index=options.index(default))
    if kind == "None":
        return
    value = numbers[-1] if numbers else None
    x = next((c for c in result.columns if c != value), None)
    fig = None
    if kind == "Map":
        fig = make_map(result, value)
    elif kind == "Scatter" and len(numbers) >= 2:
        fig = px.scatter(result, x=numbers[0], y=numbers[1])
    elif value and x:
        if kind == "Bar":
            fig = px.bar(result, x=x, y=value)
        elif kind == "Line":
            fig = px.line(result, x=x, y=value)
        elif kind == "Pie":
            fig = px.pie(result, names=x, values=value)
    if fig is None:
        st.info("This result doesn't have the columns needed for that chart. "
                "Maps need latitude/longitude, a country column, or US states.")
    else:
        st.plotly_chart(fig)


st.set_page_config(page_title="AI SQL Data Agent", layout="wide")
st.title("📊 AI SQL Data Agent")
st.caption("Your column names, sample values and query results are sent to Groq.")

uploaded = st.file_uploader("Upload CSV", type=["csv"])
if uploaded:
    try:
        df = load_csv(uploaded.getvalue())
    except Exception as e:
        st.error(f"Could not read this CSV: {e}")
        st.stop()
    st.subheader("📄 Data Preview")
    st.dataframe(df.head())

    question = st.text_input("💬 Ask your question")
    if st.button("Ask") and question:
        st.session_state.pop("output", None)
        try:
            with st.spinner("Working..."):
                st.session_state.output = (uploaded.getvalue(), question, *answer_question(df, question))
        except Exception as e:
            st.error(f"Something went wrong: {e}")

    # Saved so that changing the chart type doesn't call the AI again
    output = st.session_state.get("output")
    if output and output[0] == uploaded.getvalue():
        _, asked, sql, result, answer = output
        st.subheader("🤖 Answer")
        st.write(answer)
        st.subheader("📊 Result")
        st.dataframe(result)
        st.download_button("Download result", result.to_csv(index=False), "result.csv", "text/csv")
        with st.expander("SQL query"):
            st.code(sql, language="sql")
        show_chart(result, asked)
