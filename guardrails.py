"""Guardrails enforced in code, not in the prompt: PII redaction and hard policy caps.
The caps mirror policy.md; the server checks them on every high-risk call (at request time and
again at execution time, since the DB can change while a request waits for a human)."""
import re
from datetime import date

from bank import TODAY

MAX_REFUND = 250.00
REFUND_WINDOW_DAYS = 90
FEE_REFUNDS_PER_YEAR = 1
MAX_DISPUTE = 2000.00
DISPUTE_WINDOW_DAYS = 120
DISPUTE_REASONS = ("fraud", "not_received", "duplicate", "defective", "cancelled_subscription")

_PII = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), "[CARD]"),  # any 13-19 digit run; over-redaction is the safe side
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
]


def redact(text: str) -> str:
    for pattern, token in _PII:
        text = pattern.sub(token, text)
    return text


def _owned_txn(conn, customer_id, txn_id):
    return conn.execute("SELECT t.* FROM transactions t JOIN cards c ON c.id = t.card_id "
                        "WHERE t.id=? AND c.customer_id=?", (txn_id, customer_id)).fetchone()


def _common(conn, customer_id, txn_id):
    cust = conn.execute("SELECT status FROM customers WHERE id=?", (customer_id,)).fetchone()
    if cust is None:
        return None, ["unknown customer"]
    v = ["account is flagged for fraud review: high-risk actions are blocked, escalate"] \
        if cust["status"] == "flagged" else []
    txn = _owned_txn(conn, customer_id, txn_id)
    if txn is None:
        v.append(f"{txn_id} is not a transaction on this customer's cards")
    return txn, v


def check_refund(conn, customer_id: str, txn_id: str, amount: float) -> list[str]:
    txn, v = _common(conn, customer_id, txn_id)
    if txn is None:
        return v
    if txn["category"] != "fee":
        v.append("only bank fees can be refunded; merchant charges must be disputed")
    if (TODAY - date.fromisoformat(txn["posted"])).days > REFUND_WINDOW_DAYS:
        v.append(f"fee posted more than {REFUND_WINDOW_DAYS} days ago")
    refunded = conn.execute("SELECT COALESCE(SUM(amount),0) FROM refunds WHERE txn_id=?", (txn_id,)).fetchone()[0]
    if amount > txn["amount"] - refunded + 1e-9:
        v.append(f"amount exceeds refundable balance ${txn['amount'] - refunded:.2f}")
    if amount > MAX_REFUND:
        v.append(f"over the agent refund cap of ${MAX_REFUND:.2f}: escalate")
    recent = conn.execute("SELECT COUNT(*) FROM refunds r JOIN transactions t ON t.id=r.txn_id "
                          "JOIN cards c ON c.id=t.card_id WHERE c.customer_id=? AND r.created_at >= ?",
                          (customer_id, date(TODAY.year - 1, TODAY.month, TODAY.day).isoformat())).fetchone()[0]
    if recent >= FEE_REFUNDS_PER_YEAR:
        v.append("customer already received a fee refund in the last 12 months")
    if conn.execute("SELECT 1 FROM disputes WHERE txn_id=? AND status='open'", (txn_id,)).fetchone():
        v.append("transaction has an open dispute")
    return v


def check_dispute(conn, customer_id: str, txn_id: str, reason: str) -> list[str]:
    txn, v = _common(conn, customer_id, txn_id)
    if txn is None:
        return v
    if reason not in DISPUTE_REASONS:
        v.append(f"reason must be one of {DISPUTE_REASONS}")
    if txn["category"] == "fee":
        v.append("bank fees are refunded, not disputed")
    if txn["status"] != "posted":
        v.append("pending transactions cannot be disputed until they post")
    if (TODAY - date.fromisoformat(txn["posted"])).days > DISPUTE_WINDOW_DAYS:
        v.append(f"transaction posted more than {DISPUTE_WINDOW_DAYS} days ago")
    if txn["amount"] > MAX_DISPUTE:
        v.append(f"over the agent dispute cap of ${MAX_DISPUTE:.2f}: escalate")
    if conn.execute("SELECT 1 FROM disputes WHERE txn_id=?", (txn_id,)).fetchone():
        v.append("transaction already has a dispute")
    return v
