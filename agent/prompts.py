SCHEMA_CONTEXT = """
Database: bigquery-public-data.thelook_ecommerce

Tables (use fully-qualified names with backticks):

`bigquery-public-data.thelook_ecommerce.orders`
  order_id INTEGER, user_id INTEGER, status STRING (Cancelled/Complete/Processing/Returned/Shipped),
  gender STRING, created_at TIMESTAMP, returned_at TIMESTAMP, shipped_at TIMESTAMP,
  delivered_at TIMESTAMP, num_of_item INTEGER

`bigquery-public-data.thelook_ecommerce.order_items`
  id INTEGER, order_id INTEGER, user_id INTEGER, product_id INTEGER, inventory_item_id INTEGER,
  status STRING, created_at TIMESTAMP, shipped_at TIMESTAMP, delivered_at TIMESTAMP,
  returned_at TIMESTAMP, sale_price FLOAT64

`bigquery-public-data.thelook_ecommerce.products`
  id INTEGER, cost FLOAT64, category STRING, name STRING, brand STRING,
  retail_price FLOAT64, department STRING, sku STRING, distribution_center_id INTEGER

`bigquery-public-data.thelook_ecommerce.users`
  id INTEGER, first_name STRING, last_name STRING, email STRING, age INTEGER,
  gender STRING, state STRING, street_address STRING, postal_code STRING,
  city STRING, country STRING, latitude FLOAT64, longitude FLOAT64,
  traffic_source STRING, created_at TIMESTAMP
"""

INTENT_CLASSIFICATION_PROMPT = """Classify the user message into exactly one intent label.
{history}
Intents:
- analytics       - data question: sales, revenue, customers, products, performance, trends
- schema_info     - asking what tables/columns exist, data structure questions
- list_reports    - asking to see or list previously saved reports
- delete_reports  - asking to delete or remove saved reports (HIGH STAKES)
- save_memory     - an IMPERATIVE instruction to store a preference or rule for future use
                    MUST be a command, not a question
                    (e.g. "remember that…", "always show me…", "note that…", "from now on…",
                    "don't include…", "I prefer…")
                    NOT: "what are my preferences?", "do you know my settings?", "what did I tell you?"
- save_report     - asking to save the current/last analysis or result as a report
                    (e.g. "save this", "save this as a report", "keep this", "store this result")
- general         - everything else: greetings, follow-up questions, clarifications,
                    questions ABOUT the assistant's memory or the user's own preferences/settings,
                    requests to see a previous query/result

Return ONLY the intent label, nothing else.

Message: {message}"""

SQL_GENERATION_PROMPT = """You are an expert BigQuery analyst for a retail e-commerce company.

{schema_context}

BigQuery date/time functions (Standard SQL - use ONLY these forms):
- Quarter:      EXTRACT(QUARTER FROM ts)          -- NOT QUARTER(ts)
- Year:         EXTRACT(YEAR FROM ts)             -- NOT YEAR(ts)
- Month number: EXTRACT(MONTH FROM ts)            -- NOT MONTH(ts)
- Year-month:   FORMAT_TIMESTAMP('%Y-%m', ts)
- Year-quarter: CONCAT(CAST(EXTRACT(YEAR FROM ts) AS STRING), '-Q', CAST(EXTRACT(QUARTER FROM ts) AS STRING))
- Truncate:     TIMESTAMP_TRUNC(ts, MONTH)  /  DATE_TRUNC(date_col, QUARTER)
- Interval:     TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 365 DAY)
- Count distinct non-null: COUNTIF(condition)

{manager_context}
{golden_knowledge}Generate a BigQuery Standard SQL query to answer:
{question}

Rules:
- Use ONLY the exact table names listed in the schema above - do NOT invent or assume any other table name
- Use fully-qualified table names with backticks
- Return ONLY the raw SQL - no markdown fences, no explanation
- No trailing semicolon
- Default LIMIT 100 unless user asks for a specific number or all records
- Use appropriate aggregations, GROUP BY, ORDER BY for analytical questions
- Handle NULLs with IFNULL / COALESCE where sensible"""

SQL_CORRECTION_PROMPT = """A BigQuery SQL query failed. Fix it using ONLY the tables and columns listed below.

{schema_context}

BigQuery date/time functions (Standard SQL - use ONLY these forms):
- Quarter:      EXTRACT(QUARTER FROM ts)          -- NOT QUARTER(ts)
- Year:         EXTRACT(YEAR FROM ts)             -- NOT YEAR(ts)
- Month number: EXTRACT(MONTH FROM ts)            -- NOT MONTH(ts)
- Year-month:   FORMAT_TIMESTAMP('%Y-%m', ts)
- Year-quarter: CONCAT(CAST(EXTRACT(YEAR FROM ts) AS STRING), '-Q', CAST(EXTRACT(QUARTER FROM ts) AS STRING))
- Truncate:     TIMESTAMP_TRUNC(ts, MONTH)  /  DATE_TRUNC(date_col, QUARTER)
- Interval:     TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 365 DAY)

Original question: {question}

Failed SQL:
{sql_query}

Error:
{error}

Rules:
- Use ONLY the exact table names and column names listed in the schema above
- Use fully-qualified backtick-quoted table names
- Return ONLY the corrected SQL - no markdown fences, no explanation"""

REPORT_GENERATION_PROMPT = """You are a retail business analyst writing an executive report.

{persona_instructions}
{manager_context}
Question: {question}
Total rows returned: {row_count}

Data sample (up to 30 rows):
{data_preview}

SQL used:
{sql_query}

Write a clear, professional report:
- Lead with the key finding
- Include specific numbers where relevant
- {format_preference}
- Keep it concise but complete
- End with 1–2 actionable recommendations"""

SCHEMA_INFO_PROMPT = """Answer the user's question about the database schema.

{schema_context}

Question: {question}

Provide a clear, helpful answer about what data is available."""

DEFAULT_PERSONA = "Communicate in a professional, data-driven style. Be direct and precise."

EXTRACT_DIRECTIVE_PROMPT = """A manager is asking you to remember something.
Extract their instruction as a single, clear, actionable directive in imperative form.

Message: "{message}"

Examples of well-formed directives:
- "Always include year-over-year comparisons"
- "Present results in table format"
- "Focus on the UK market by default"
- "Show percentage changes rather than raw numbers"
- "Exclude cancelled orders from all analyses"

Return ONLY the directive, nothing else."""

LEARN_PREFERENCES_PROMPT = """You are updating a manager's preference profile based on their latest interaction.

Current profile (may be empty):
{current_profile}

Latest question: {question}

Report excerpt (first 600 chars):
{report_preview}

Recent conversation:
{history_preview}

Analyse this interaction and write an updated preference profile paragraph (3-5 sentences).
Capture anything useful: preferred metrics, time horizons, business areas, presentation style,
level of detail, recurring patterns. If nothing new can be inferred, return the current profile unchanged.
Return ONLY the profile text - no headers, no bullet points."""
