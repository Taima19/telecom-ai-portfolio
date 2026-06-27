
import json
import logging
from pathlib import Path

from db_client import (
    get_high_risk_customer,
    get_recent_complaint,
    get_recent_support_interaction,
    get_latest_invoice,
    get_high_value_customers,
)
from llm_client import call_llm

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def save_output(filename: str, data: dict):
    """Save prompt result to outputs/ folder for review."""
    path = OUTPUT_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    log.info(f"Saved → {path}")


# ─────────────────────────────────────────────────────────────
# PROMPT 1: Complaint Summarization
# Technique: Structured summarization with a strict output format
# ─────────────────────────────────────────────────────────────

def prompt_1_complaint_summary(customer: dict) -> str:
    """
    Summarizes a customer complaint into a structured agent-assist card.
    Use case: Display at the top of a call center agent's screen when
    a high-risk customer calls in.
    """
    log.info("Running Prompt 1: Complaint Summary")

    complaint = get_recent_complaint(customer["customer_id"])
    if not complaint:
        log.warning("No complaint found for this customer — skipping Prompt 1.")
        return ""

    system = """You are a customer experience analyst at a telecom company.
You summarize customer complaints into concise agent-assist cards.
Always respond in the following JSON format and nothing else:
{
  "severity":      "High | Medium | Low",
  "category":      "<complaint category>",
  "issue_summary": "<one sentence, under 20 words>",
  "customer_mood": "Frustrated | Neutral | Satisfied",
  "suggested_open": "<opening line the agent should say to the customer>"
}"""

    user = f"""Customer profile:
- Name: {customer['full_name']}
- Segment: {customer['customer_segment']}
- Churn risk: {customer['risk_level']} ({customer['churn_score']:.2f})
- Plan: {customer['plan_name']} ({customer['monthly_fee_jod']} JOD/month)

Most recent complaint:
- Category: {complaint['complaint_category']}
- Description: {complaint['complaint_description']}
- Severity: {complaint['severity']}
- Status: {complaint['status']}
- Resolution so far: {complaint['resolved_date'] or 'Not resolved'}

Generate the agent-assist card."""

    response = call_llm(
        user_message=user,
        system_message=system,
        temperature=0.0,   # deterministic — same output every run
        max_tokens=300,
    )

    response.print_summary()

    try:
        result = json.loads(response.content)
    except json.JSONDecodeError:
        log.warning("Model did not return valid JSON. Raw output saved.")
        result = {"raw": response.content}

    save_output("prompt1_complaint_summary.json", {
        "customer_id": customer["customer_id"],
        "input": {"customer": customer, "complaint": complaint},
        "output": result,
        "tokens": response.total_tokens,
    })
    return response.content


# ─────────────────────────────────────────────────────────────
# PROMPT 2: Churn Win-Back SMS
# Technique: Constrained generation — specific format, length, tone
# ─────────────────────────────────────────────────────────────

def prompt_2_churn_winback_sms(customer: dict) -> str:
    """
    Drafts a personalized retention SMS for a high-risk customer.
    Use case: Automated outbound SMS triggered when churn score > 0.75.
    """
    log.info("Running Prompt 2: Churn Win-Back SMS")

    system = """You are a retention copywriter for a telecom company.
Write personalized SMS messages that are:
- Under 160 characters (one SMS unit)
- Warm and personal, not robotic
- Focused on the customer's specific risk reason
- Ending with a clear call to action
Do not use emoji. Do not mention competitors. Do not promise anything that requires manager approval.
Respond with only the SMS text — no explanation, no labels."""

    user = f"""Write a retention SMS for this customer:
- Name: {customer['full_name']}
- Segment: {customer['customer_segment']}
- Current plan: {customer['plan_name']} at {customer['monthly_fee_jod']} JOD/month
- Churn risk score: {customer['churn_score']:.2f} ({customer['risk_level']})
- Main reason they might leave: {customer['main_risk_reason']}
- 6-month revenue: {customer['total_revenue_6m_jod']} JOD (they are valuable)
- Recommended action from our system: {customer['recommended_action']}"""

    response = call_llm(
        user_message=user,
        system_message=system,
        temperature=0.4,   # slight creativity — messages should feel natural
        max_tokens=80,
    )

    response.print_summary()

    save_output("prompt2_winback_sms.json", {
        "customer_id": customer["customer_id"],
        "input": customer,
        "output": {"sms_text": response.content, "char_count": len(response.content)},
        "tokens": response.total_tokens,
    })
    return response.content


# ─────────────────────────────────────────────────────────────
# PROMPT 3: Support Intent Classification
# Technique: Zero-shot classification with constrained label set
# ─────────────────────────────────────────────────────────────

def prompt_3_intent_classification(customer: dict) -> str:
    """
    Classifies a support interaction into a structured intent label.
    Use case: Route incoming contacts to the right team before a human reads them.
    """
    log.info("Running Prompt 3: Support Intent Classification")

    interaction = get_recent_support_interaction(customer["customer_id"])
    if not interaction:
        log.warning("No support interaction found — skipping Prompt 3.")
        return ""

    system = """You are a contact center AI classifier.
Classify each support interaction into exactly one primary intent and one sub-intent.
Allowed primary intents: Billing | Technical | Account | Retention | General
Respond only in this JSON format:
{
  "primary_intent":  "<intent>",
  "sub_intent":      "<specific sub-issue in 3-5 words>",
  "urgency":         "High | Medium | Low",
  "routing_team":    "<team name: Billing / Network / Account Management / Retention / Tier1>",
  "confidence":      <float between 0.0 and 1.0>
}"""

    user = f"""Classify this support interaction:
- Channel: {interaction['channel']}
- Reason category logged by agent: {interaction['reason_category']}
- Issue type: {interaction['issue_type']}
- Priority flagged: {interaction['priority']}
- Customer sentiment: {interaction['customer_sentiment']}
- Resolution summary: {interaction['resolution_status'] or 'Unresolved'}"""

    response = call_llm(
        user_message=user,
        system_message=system,
        temperature=0.0,
        max_tokens=150,
    )

    response.print_summary()

    try:
        result = json.loads(response.content)
    except json.JSONDecodeError:
        result = {"raw": response.content}

    save_output("prompt3_intent_classification.json", {
        "customer_id": customer["customer_id"],
        "input": interaction,
        "output": result,
        "tokens": response.total_tokens,
    })
    return response.content


# ─────────────────────────────────────────────────────────────
# PROMPT 4: Retention Offer Recommendation
# Technique: Chain-of-thought — model reasons before deciding
# ─────────────────────────────────────────────────────────────

def prompt_4_retention_recommendation(customer: dict) -> str:
    """
    Generates a structured retention recommendation using step-by-step reasoning.
    Use case: Populate a next-best-action recommendation for the CRM.
    """
    log.info("Running Prompt 4: Retention Recommendation (Chain-of-Thought)")

    system = """You are a senior CVM (Customer Value Management) analyst at a telecom company.
Your job is to recommend the best retention action for at-risk customers.

Think through the problem step by step:
Step 1: Assess the customer's value (revenue, segment).
Step 2: Identify the primary churn risk driver.
Step 3: Match a retention action to the risk driver.
Step 4: State the expected outcome.

Then output your final recommendation in this JSON format:
{
  "reasoning_summary": "<2-3 sentences explaining your logic>",
  "recommended_action": "<specific action>",
  "offer_type": "Discount | Plan Upgrade | Loyalty Reward | Service Fix | Human Outreach",
  "urgency": "Immediate (within 24h) | This week | Next campaign cycle",
  "expected_outcome": "<what you expect to happen if this action is taken>",
  "risk_if_no_action": "<what likely happens if nothing is done>"
}"""

    user = f"""Recommend a retention action for this customer:

Customer profile:
- Segment: {customer['customer_segment']}
- Value tier: {customer['value_segment']}
- Monthly ARPU: {customer['arpu_jod']} JOD
- 6-month total revenue: {customer['total_revenue_6m_jod']} JOD
- City: {customer['city']}

Current plan:
- Plan: {customer['plan_name']} ({customer['plan_category']})
- Monthly fee: {customer['monthly_fee_jod']} JOD
- Data allowance: {customer['data_allowance_gb']} GB

Churn signals:
- Churn score: {customer['churn_score']:.2f} (scale 0-1, higher = more likely to churn)
- Risk level: {customer['risk_level']}
- Main risk reason: {customer['main_risk_reason']}
- System-suggested action: {customer['recommended_action']}"""

    response = call_llm(
        user_message=user,
        system_message=system,
        temperature=0.2,
        max_tokens=400,
    )

    response.print_summary()

    try:
        result = json.loads(response.content)
    except json.JSONDecodeError:
        result = {"raw": response.content}

    save_output("prompt4_retention_recommendation.json", {
        "customer_id": customer["customer_id"],
        "input": customer,
        "output": result,
        "tokens": response.total_tokens,
    })
    return response.content


# ─────────────────────────────────────────────────────────────
# PROMPT 5: Invoice Plain-Language Explanation
# Technique: Persona-driven generation for a non-technical audience
# ─────────────────────────────────────────────────────────────

def prompt_5_bill_explanation(customer: dict) -> str:
    """
    Explains a customer's invoice in plain, friendly language.
    Use case: Self-service chatbot response when customer asks "why is my bill high?"
    """
    log.info("Running Prompt 5: Bill Plain-Language Explanation")

    invoice = get_latest_invoice(customer["customer_id"])
    if not invoice:
        log.warning("No invoice found for this customer — skipping Prompt 5.")
        return ""

    system = """You are a friendly billing assistant at a telecom company.
Explain bills in simple, clear language that any customer can understand.
Rules:
- No technical jargon
- Be empathetic if the bill seems high
- Use the customer's first name
- Keep the explanation under 100 words
- End with one actionable tip (e.g., autopay, data tracking)
- Do not apologize for the company unless there was a service failure"""

    first_name = customer["full_name"].split()[0]
    outstanding = float(invoice["subtotal_jod"])
    overage = float(invoice["total_amount_jod"]) - float(invoice["monthly_fee_jod"])

    user = f"""Explain this invoice to the customer in plain language:

Customer first name: {first_name}
Plan: {invoice['plan_name']} ({invoice['monthly_fee_jod']} JOD/month base fee)
Invoice total: {invoice['total_amount_jod']} JOD
Amount still owed: {invoice['subtotal_jod']} JOD
Invoice status: {invoice['payment_status']}
Due date: {invoice['due_date']}
Additional charges beyond base plan: {overage:.2f} JOD
Customer churn risk: {customer['risk_level']} — handle with care"""

    response = call_llm(
        user_message=user,
        system_message=system,
        temperature=0.5,   # more natural language — some variation is fine
        max_tokens=150,
    )

    response.print_summary()

    save_output("prompt5_bill_explanation.json", {
        "customer_id": customer["customer_id"],
        "input": {"customer": customer, "invoice": invoice},
        "output": {"explanation": response.content},
        "tokens": response.total_tokens,
    })
    return response.content


# ─────────────────────────────────────────────────────────────
# MAIN — Run all 5 prompts
# ─────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*60)
    print("  DAY 1 — 5 TELECOM PROMPTS WITH REAL ZAIN DATA")
    print("="*60 + "\n")

    # Load one high-risk customer — used across all prompts
    customer = get_high_risk_customer()
    if not customer:
        log.error("No high-risk active customer found in DB. Check your database.")
        return

    log.info(f"Working with customer: {customer['full_name']} | "
             f"Risk: {customer['risk_level']} | Score: {customer['churn_score']:.2f}")

    total_tokens = 0
    results = {}

    # Run all 5 prompts
    for name, fn in [
        ("prompt_1_complaint_summary",       lambda: prompt_1_complaint_summary(customer)),
        ("prompt_2_churn_winback_sms",       lambda: prompt_2_churn_winback_sms(customer)),
        ("prompt_3_intent_classification",   lambda: prompt_3_intent_classification(customer)),
        ("prompt_4_retention_recommendation",lambda: prompt_4_retention_recommendation(customer)),
        ("prompt_5_bill_explanation",        lambda: prompt_5_bill_explanation(customer)),
    ]:
        print(f"\n{'─'*60}")
        print(f"  {name.replace('_', ' ').upper()}")
        print(f"{'─'*60}")
        results[name] = fn()

    # Token cost summary
    print("\n" + "="*60)
    print("  DAY 1 COMPLETE")
    print("="*60)
    print("Check day01_llm_fundamentals/outputs/ for saved JSON results.")
    print("Next: git add, commit, and push your work.\n")


if __name__ == "__main__":
    main()