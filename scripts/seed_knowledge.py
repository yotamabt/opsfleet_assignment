"""
Seed the Golden Knowledge base with expert-crafted (question, SQL, report) trios
for the bigquery-public-data.thelook_ecommerce dataset.

Run once after first startup:
    docker compose run --rm app python scripts/seed_knowledge.py

The script embeds each question and stores the trio in PostgreSQL.
Requires LLM_PROVIDER and the associated credentials (GOOGLE_API_KEY or
OLLAMA_BASE_URL) to be set - same as the main application.
"""

import os
import sys

# Allow running from project root without installing the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from reports.knowledge import GoldenKnowledgeStore

# ------------------------------------------------------------------ #
#  Expert-crafted trios for thelook_ecommerce                         #
# ------------------------------------------------------------------ #

TRIOS = [
    {
        "question": "What are the top 10 products by total revenue?",
        "sql": """SELECT
    p.name,
    p.category,
    ROUND(SUM(oi.sale_price), 2) AS total_revenue,
    COUNT(DISTINCT oi.order_id) AS orders
FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
JOIN `bigquery-public-data.thelook_ecommerce.products` p ON oi.product_id = p.id
WHERE oi.status = 'Complete'
GROUP BY p.name, p.category
ORDER BY total_revenue DESC
LIMIT 10""",
        "report": (
            "The top 10 products by completed-order revenue are led by outerwear and footwear. "
            "The #1 product generates significantly more revenue than lower-ranked items, "
            "suggesting a concentration risk. Recommend ensuring sufficient inventory and "
            "exploring cross-sell opportunities with adjacent categories."
        ),
    },
    {
        "question": "What is the monthly revenue trend for the past 12 months?",
        "sql": """SELECT
    FORMAT_TIMESTAMP('%Y-%m', oi.created_at) AS month,
    ROUND(SUM(oi.sale_price), 2) AS revenue,
    COUNT(DISTINCT oi.order_id) AS orders
FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
WHERE oi.status = 'Complete'
  AND oi.created_at >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 365 DAY)
GROUP BY month
ORDER BY month""",
        "report": (
            "Monthly revenue has shown a consistent upward trend over the past 12 months, "
            "with notable peaks during holiday periods. Order volume tracks closely with revenue, "
            "indicating stable average order values. Recommend investing in Q4 inventory planning."
        ),
    },
    {
        "question": "What is the return rate by product category?",
        "sql": """SELECT
    p.category,
    COUNT(*) AS total_items,
    COUNTIF(oi.status = 'Returned') AS returned,
    ROUND(100.0 * COUNTIF(oi.status = 'Returned') / COUNT(*), 2) AS return_rate_pct
FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
JOIN `bigquery-public-data.thelook_ecommerce.products` p ON oi.product_id = p.id
GROUP BY p.category
ORDER BY return_rate_pct DESC""",
        "report": (
            "Return rates vary significantly by category. Fashion categories (dresses, swimwear) "
            "typically have the highest return rates due to fit issues, while accessories and "
            "hard goods have lower rates. Categories above 15% return rate warrant size guide "
            "improvements and product description audits."
        ),
    },
    {
        "question": "How does average order value compare across customer age groups?",
        "sql": """SELECT
    CASE
        WHEN u.age < 25 THEN 'Under 25'
        WHEN u.age BETWEEN 25 AND 34 THEN '25–34'
        WHEN u.age BETWEEN 35 AND 44 THEN '35–44'
        WHEN u.age BETWEEN 45 AND 54 THEN '45–54'
        ELSE '55+'
    END AS age_group,
    ROUND(SUM(oi.sale_price) / COUNT(DISTINCT oi.order_id), 2) AS avg_order_value,
    COUNT(DISTINCT oi.order_id) AS total_orders
FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
JOIN `bigquery-public-data.thelook_ecommerce.users` u ON oi.user_id = u.id
WHERE oi.status = 'Complete'
GROUP BY age_group
ORDER BY avg_order_value DESC""",
        "report": (
            "The 35–54 age segment shows the highest average order value, representing the "
            "core high-value customer base. The Under 25 segment has the lowest AOV but "
            "highest order frequency. Marketing strategy should focus premium products on "
            "35–54 while using loyalty programs to grow the Under 25 cohort's spend."
        ),
    },
    {
        "question": "What are the top 5 product categories by total revenue?",
        "sql": """SELECT
    p.category,
    ROUND(SUM(oi.sale_price), 2) AS total_revenue,
    COUNT(DISTINCT oi.order_id) AS orders,
    COUNT(DISTINCT oi.product_id) AS unique_products
FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
JOIN `bigquery-public-data.thelook_ecommerce.products` p ON oi.product_id = p.id
WHERE oi.status = 'Complete'
GROUP BY p.category
ORDER BY total_revenue DESC
LIMIT 5""",
        "report": (
            "The top 5 categories account for the majority of completed-order revenue. "
            "Outerwear and Footwear consistently lead, driven by high unit prices. "
            "Consider expanding product depth in top categories and reducing SKU count "
            "in lower-performing ones to improve inventory efficiency."
        ),
    },
    {
        "question": "How many new customers signed up each month this year?",
        "sql": """SELECT
    FORMAT_TIMESTAMP('%Y-%m', u.created_at) AS month,
    COUNT(*) AS new_customers
FROM `bigquery-public-data.thelook_ecommerce.users` u
WHERE EXTRACT(YEAR FROM u.created_at) = EXTRACT(YEAR FROM CURRENT_TIMESTAMP())
GROUP BY month
ORDER BY month""",
        "report": (
            "New customer acquisition shows seasonal patterns aligned with marketing campaigns. "
            "Months with promotion events typically see 2–3× the baseline acquisition rate. "
            "Recommend correlating acquisition months with first-order conversion rates to "
            "identify which campaigns deliver highest-LTV customers."
        ),
    },
    {
        "question": "What is the revenue by traffic source (how customers found us)?",
        "sql": """SELECT
    u.traffic_source,
    ROUND(SUM(oi.sale_price), 2) AS total_revenue,
    COUNT(DISTINCT oi.user_id) AS customers,
    ROUND(SUM(oi.sale_price) / COUNT(DISTINCT oi.user_id), 2) AS revenue_per_customer
FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
JOIN `bigquery-public-data.thelook_ecommerce.users` u ON oi.user_id = u.id
WHERE oi.status = 'Complete'
GROUP BY u.traffic_source
ORDER BY total_revenue DESC""",
        "report": (
            "Organic search and email channels deliver the highest revenue per customer, "
            "indicating strong intent and loyalty. Paid social brings high volume but lower "
            "revenue per customer, suggesting it attracts more price-sensitive buyers. "
            "Recommend shifting budget toward email retention and SEO over paid acquisition."
        ),
    },
    {
        "question": "What is the order cancellation rate and which status categories exist?",
        "sql": """SELECT
    o.status,
    COUNT(*) AS order_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER(), 2) AS pct_of_total
FROM `bigquery-public-data.thelook_ecommerce.orders` o
GROUP BY o.status
ORDER BY order_count DESC""",
        "report": (
            "The majority of orders reach 'Complete' status. Cancellation and return rates "
            "warrant attention - each represents lost revenue and fulfilment cost. "
            "Recommend investigating the primary cancellation reason (payment failure vs. "
            "customer-initiated) and implementing an exit-intent offer to recover at-risk orders."
        ),
    },
    {
        "question": "Which products have the highest profit margin (retail price minus cost)?",
        "sql": """SELECT
    p.name,
    p.category,
    p.brand,
    ROUND(p.retail_price, 2) AS retail_price,
    ROUND(p.cost, 2) AS cost,
    ROUND(p.retail_price - p.cost, 2) AS margin,
    ROUND(100.0 * (p.retail_price - p.cost) / p.retail_price, 2) AS margin_pct
FROM `bigquery-public-data.thelook_ecommerce.products` p
WHERE p.retail_price > 0 AND p.cost > 0
ORDER BY margin_pct DESC
LIMIT 20""",
        "report": (
            "High-margin products are concentrated in accessories and private-label categories. "
            "Promoting high-margin SKUs through featured placements and bundle deals can "
            "meaningfully improve gross margin mix. The top 20 products shown here represent "
            "prime candidates for promotional investment."
        ),
    },
    {
        "question": "What is the revenue contribution of male vs female customers?",
        "sql": """SELECT
    u.gender,
    ROUND(SUM(oi.sale_price), 2) AS total_revenue,
    COUNT(DISTINCT oi.user_id) AS customers,
    ROUND(SUM(oi.sale_price) / COUNT(DISTINCT oi.user_id), 2) AS revenue_per_customer,
    ROUND(100.0 * SUM(oi.sale_price) / SUM(SUM(oi.sale_price)) OVER(), 2) AS pct_of_total
FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
JOIN `bigquery-public-data.thelook_ecommerce.users` u ON oi.user_id = u.id
WHERE oi.status = 'Complete' AND u.gender IN ('M', 'F')
GROUP BY u.gender
ORDER BY total_revenue DESC""",
        "report": (
            "Revenue is split between male and female customers with both segments showing "
            "strong engagement. Revenue per customer is the key metric to watch - any gap "
            "here suggests an opportunity to tailor product assortment or promotions to "
            "the lower-spending segment."
        ),
    },
    {
        "question": "What are the top 10 brands by total sales volume?",
        "sql": """SELECT
    p.brand,
    ROUND(SUM(oi.sale_price), 2) AS total_revenue,
    COUNT(DISTINCT oi.order_id) AS orders,
    COUNT(*) AS items_sold
FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
JOIN `bigquery-public-data.thelook_ecommerce.products` p ON oi.product_id = p.id
WHERE oi.status = 'Complete'
GROUP BY p.brand
ORDER BY total_revenue DESC
LIMIT 10""",
        "report": (
            "The top 10 brands drive a disproportionate share of total revenue. "
            "The leading brand's revenue typically exceeds the 10th-ranked brand by 3–5×. "
            "Negotiating preferential terms with top-performing brands and reducing "
            "tail-brand SKU count can improve margin and simplify inventory management."
        ),
    },
    {
        "question": "How does revenue compare year over year by quarter?",
        "sql": """SELECT
    EXTRACT(YEAR FROM oi.created_at) AS year,
    EXTRACT(QUARTER FROM oi.created_at) AS quarter,
    ROUND(SUM(oi.sale_price), 2) AS revenue,
    COUNT(DISTINCT oi.order_id) AS orders
FROM `bigquery-public-data.thelook_ecommerce.order_items` oi
WHERE oi.status = 'Complete'
GROUP BY year, quarter
ORDER BY year, quarter""",
        "report": (
            "Year-over-year quarterly comparison reveals growth trends and seasonality patterns. "
            "Q4 consistently outperforms other quarters, driven by holiday shopping. "
            "YoY growth rate is the primary health indicator - declining growth in any quarter "
            "warrants a root-cause analysis before the next budget cycle."
        ),
    },
]


def main() -> None:
    store = GoldenKnowledgeStore()
    print(f"Seeding {len(TRIOS)} expert trios into golden knowledge base…")
    for i, trio in enumerate(TRIOS, 1):
        print(f"  [{i}/{len(TRIOS)}] {trio['question'][:60]}…", end=" ", flush=True)
        store.store_trio(
            question=trio["question"],
            sql=trio["sql"],
            report=trio["report"],
        )
        print("✓")
    print(f"\nDone. {len(TRIOS)} trios stored.")
    print("The agent will now retrieve relevant examples for similar questions.")


if __name__ == "__main__":
    main()
