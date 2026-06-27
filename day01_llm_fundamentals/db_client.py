import sqlite3
import logging
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "zain_customer_360_ai_demo.db"


def get_connection() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. "
            "Run zain_jordan_customer_360_class_1.ipynb first."
        )
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # returns dict-like rows
    return conn


def fetch_one(query: str, params: tuple = ()) -> Optional[dict]:
    with get_connection() as conn:
        row = conn.execute(query, params).fetchone()
        return dict(row) if row else None


def fetch_all(query: str, params: tuple = ()) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]


# --- Telecom-specific queries used throughout the study plan ---

def get_high_risk_customer() -> Optional[dict]:
    """Returns one high-risk customer with full profile for prompt testing."""
    return fetch_one("""
        SELECT
            c.customer_id,
            c.full_name,
            c.age_group,
            c.city,
            c.customer_segment,
            p.plan_name,
            p.plan_category,
            p.monthly_fee_jod,
            p.data_allowance_gb,
            cs.churn_score,
            cs.risk_level,
            cs.main_risk_reason,
            cs.recommended_action,
            cv.value_segment,
            cv.arpu_jod,
            cv.total_revenue_6m_jod
        FROM customers c
        JOIN subscriptions s ON c.customer_id = s.customer_id
        JOIN plans p ON s.plan_id = p.plan_id
        JOIN customer_churn_scores cs ON c.customer_id = cs.customer_id
        JOIN customer_value_segments cv ON c.customer_id = cv.customer_id
        WHERE cs.risk_level = 'High'
        AND c.status = 'Active'
        ORDER BY cs.churn_score DESC
        LIMIT 1
    """)


def get_recent_complaint(customer_id: str) -> Optional[dict]:
    """Returns the most recent complaint for a given customer."""
    return fetch_one("""
        SELECT
            complaint_category,
            complaint_description,
            severity,
            status,
            resolved_date,
compensation_amount_jod
        FROM complaints
        WHERE customer_id = ?
        ORDER BY complaint_date DESC
        LIMIT 1
    """, (customer_id,))


def get_recent_support_interaction(customer_id: str) -> Optional[dict]:
    """Returns the most recent support interaction for a given customer."""
    return fetch_one("""
        SELECT
            channel,
            reason_category,
            issue_type,
            priority,
            customer_sentiment,
            resolution_status
        FROM support_interactions
        WHERE customer_id = ?
        ORDER BY interaction_datetime DESC
        LIMIT 1
    """, (customer_id,))


def get_latest_invoice(customer_id: str) -> Optional[dict]:
    """Returns the latest invoice for a given customer."""
    return fetch_one("""
        SELECT
            i.invoice_id,
            i.issue_date,
            i.due_date,
            i.total_amount_jod,
            i.subtotal_jod,
            i.payment_status,
            p.plan_name,
            p.monthly_fee_jod
        FROM invoices i
        JOIN accounts a ON i.account_id = a.account_id
        JOIN subscriptions s ON a.customer_id = s.customer_id
        JOIN plans p ON s.plan_id = p.plan_id
        WHERE a.customer_id = ?
        ORDER BY i.issue_date DESC
        LIMIT 1
    """, (customer_id,))


def get_high_value_customers(limit: int = 5) -> list[dict]:
    """Returns top N customers by 6-month revenue."""
    return fetch_all("""
        SELECT
            c.customer_id,
            c.full_name,
            c.customer_segment,
            cv.value_segment,
            cv.arpu_jod,
            cv.total_revenue_6m_jod,
            cs.risk_level,
            p.plan_name
        FROM customers c
        JOIN customer_value_segments cv ON c.customer_id = cv.customer_id
        JOIN customer_churn_scores cs ON c.customer_id = cs.customer_id
        JOIN subscriptions s ON c.customer_id = s.customer_id
        JOIN plans p ON s.plan_id = p.plan_id
        WHERE c.status = 'Active'
        ORDER BY cv.total_revenue_6m_jod DESC
        LIMIT ?
    """, (limit,))
