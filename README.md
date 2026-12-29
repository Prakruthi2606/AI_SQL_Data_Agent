# 📊 AI SQL Data Agent

Ask questions about your data in plain English. Upload a CSV file, type a question, and get a written answer, a result table and a chart or map. No SQL knowledge is needed.

## Features

- Upload any CSV file and preview it
- Turns your question into a SQLite query using a model hosted on Groq
- Retries once if the generated query fails
- Shows the answer, the result table and the SQL used
- Bar, line, scatter and pie charts, plus maps
- Download results as CSV
- Read-only queries: the generated SQL cannot change or delete data

## How it works

1. You upload a CSV file.
2. The column names, data types, a few sample values and your question are sent to the model.
3. The model writes a SQL query.
4. The query runs on a temporary in-memory SQLite database.
5. Up to 50 result rows are sent back to the model to write a short answer.

## Tech stack

Python, Streamlit, pandas, SQLite, Plotly, LangChain (`langchain-groq`) and Groq (`openai/gpt-oss-120b` by default).

## Project structure

```
AI_SQL_Data_Agent/
├── app.py                      # Streamlit application
├── requirements.txt            # Python packages
├── AI_SQL_Data_analyst.ipynb   # Earlier experiments
├── README.md
├── .gitignore
└── .streamlit/
    └── secrets.toml            # Your API key (never commit this)
```

## Setup

You need Python, Git and a [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/Prakruthi2606/AI_SQL_Data_Agent.git
cd AI_SQL_Data_Agent
python -m pip install -r requirements.txt
```

Create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_api_key"
```

Make sure `.gitignore` contains:

```
.streamlit/secrets.toml
data.db
```

## Run

```bash
python -m streamlit run app.py
```

Open the address shown in the terminal, usually `http://localhost:8501`.

To use a different model, set the `GROQ_MODEL` environment variable before starting the app.

## Example questions

Replace the words in brackets with names from your own dataset.

- Show the first 10 rows
- How many records are there for each [category]?
- What is the average [number column] by [category]?
- Show the top 5 [items] by [number column]
- Line chart of [number column] by year
- Show [number column] by [place] on a map

## Maps

Maps work when your data has location information: coordinates, country names or US state names. Other datasets can still use the tables and charts.

## Limitations

- CSV files only, one file at a time
- Date conversion applies only to columns with "date" in the name. Ambiguous dates are read as day/month
- City names and regions outside the US can't be mapped without coordinates
- Follow-up questions are not remembered
- The model can misread a question. Check the SQL and verify important results

## Privacy

Column names, sample values, your question and up to 50 result rows are sent to Groq. Do not upload sensitive or personal data.

## Future improvements

- Excel file support
- More map regions
- Follow-up questions
- Joining multiple files
