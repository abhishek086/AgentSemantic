"""
Generates two realistic test Excel files for column matcher testing.

Scenario
--------
  source_crm.xlsx  — data dictionary for a CRM system
  target_erp.xlsx  — data dictionary for an ERP system

The two systems use different naming conventions, so matching by name alone
is insufficient; definitions are needed.  Known correct matches are encoded
in EXPECTED_MATCHES at the bottom for use by the test suite.
"""

import pandas as pd
import os

OUT_DIR = os.path.dirname(__file__)


# ---------------------------------------------------------------------------
# Excel A — CRM (source)
# ---------------------------------------------------------------------------

CRM_DATA = [
    # ── Customer Profile table ───────────────────────────────────────────────
    {
        "table_name":        "customer_profile",
        "column_name":       "customer_id",
        "column_definition": "Unique system-generated identifier assigned to each customer upon registration",
    },
    {
        "table_name":        "customer_profile",
        "column_name":       "first_name",
        "column_definition": "Customer's given or first name as provided at registration",
    },
    {
        "table_name":        "customer_profile",
        "column_name":       "last_name",
        "column_definition": "Customer's family name or surname",
    },
    {
        "table_name":        "customer_profile",
        "column_name":       "email_address",
        "column_definition": "Primary email address used for all customer communications and login",
    },
    {
        "table_name":        "customer_profile",
        "column_name":       "phone_number",
        "column_definition": "Customer's primary contact telephone or mobile number including country code",
    },
    {
        "table_name":        "customer_profile",
        "column_name":       "date_of_birth",
        "column_definition": "Customer's date of birth used for age verification and marketing segmentation",
    },
    {
        "table_name":        "customer_profile",
        "column_name":       "country_code",
        "column_definition": "ISO 3166-1 alpha-2 two-letter country code representing the customer's billing country",
    },
    {
        "table_name":        "customer_profile",
        "column_name":       "account_status",
        "column_definition": "Current status of the customer account such as active, suspended, or closed",
    },
    # ── Transactions table ───────────────────────────────────────────────────
    {
        "table_name":        "transactions",
        "column_name":       "purchase_amount",
        "column_definition": "Total monetary value of a single purchase transaction in USD before tax",
    },
    {
        "table_name":        "transactions",
        "column_name":       "transaction_date",
        "column_definition": "Calendar date on which the purchase transaction was completed and recorded",
    },
    {
        "table_name":        "transactions",
        "column_name":       "product_category",
        "column_definition": "High-level category grouping of the purchased product or service",
    },
    {
        "table_name":        "transactions",
        "column_name":       "sales_rep_id",
        "column_definition": "Employee identifier of the sales representative who processed or assisted with the sale",
    },
    {
        "table_name":        "transactions",
        "column_name":       "discount_percent",
        "column_definition": "Percentage discount applied to the transaction at the time of purchase",
    },
    {
        "table_name":        "transactions",
        "column_name":       "payment_method",
        "column_definition": "Method of payment used by the customer such as credit card, bank transfer, or digital wallet",
    },
    # ── Support Tickets table ────────────────────────────────────────────────
    {
        "table_name":        "support_tickets",
        "column_name":       "ticket_id",
        "column_definition": "Unique reference number for a customer support request or complaint",
    },
    {
        "table_name":        "support_tickets",
        "column_name":       "ticket_priority",
        "column_definition": "Urgency level of the support ticket classified as low, medium, high, or critical",
    },
    {
        "table_name":        "support_tickets",
        "column_name":       "resolution_time_hours",
        "column_definition": "Number of hours taken to resolve and close the support ticket from creation",
    },
]


# ---------------------------------------------------------------------------
# Excel B — ERP (target)
# ---------------------------------------------------------------------------

ERP_DATA = [
    # ── Client Master table ──────────────────────────────────────────────────
    {
        "table_name":        "client_master",
        "column_name":       "cust_ref_num",
        "column_definition": "Unique reference number assigned to each client record in the ERP system",
    },
    {
        "table_name":        "client_master",
        "column_name":       "given_name",
        "column_definition": "First or given name of the client individual",
    },
    {
        "table_name":        "client_master",
        "column_name":       "family_name",
        "column_definition": "Surname or last name of the client",
    },
    {
        "table_name":        "client_master",
        "column_name":       "contact_email",
        "column_definition": "Email address used to reach the client for correspondence and notifications",
    },
    {
        "table_name":        "client_master",
        "column_name":       "mobile_no",
        "column_definition": "Client's mobile or landline telephone number for direct contact",
    },
    {
        "table_name":        "client_master",
        "column_name":       "birth_date",
        "column_definition": "Date of birth of the client used for identity and eligibility checks",
    },
    {
        "table_name":        "client_master",
        "column_name":       "geo_region",
        "column_definition": "Geographic territory or country of the client's registered business address",
    },
    {
        "table_name":        "client_master",
        "column_name":       "client_tier",
        "column_definition": "Loyalty and spending tier assigned to the client such as bronze, silver, gold or platinum",
    },
    # ── Order Records table ──────────────────────────────────────────────────
    {
        "table_name":        "order_records",
        "column_name":       "order_value",
        "column_definition": "Total monetary amount of an order placed by the client, excluding applicable taxes",
    },
    {
        "table_name":        "order_records",
        "column_name":       "order_date",
        "column_definition": "Date on which the order was confirmed and entered into the system",
    },
    {
        "table_name":        "order_records",
        "column_name":       "item_category",
        "column_definition": "Classification category for the goods or services included in the order",
    },
    {
        "table_name":        "order_records",
        "column_name":       "account_manager_id",
        "column_definition": "Staff identifier of the account manager or sales employee responsible for the order",
    },
    {
        "table_name":        "order_records",
        "column_name":       "markdown_rate",
        "column_definition": "Rate of price reduction or markdown percentage applied to the order total",
    },
    {
        "table_name":        "order_records",
        "column_name":       "settlement_method",
        "column_definition": "Financial instrument or channel through which the order was paid and settled",
    },
    # ── Incident Log table ───────────────────────────────────────────────────
    {
        "table_name":        "incident_log",
        "column_name":       "incident_ref",
        "column_definition": "Unique reference code for a logged incident or service request in the ERP",
    },
    {
        "table_name":        "incident_log",
        "column_name":       "severity_level",
        "column_definition": "Classification of an incident's severity or impact as low, medium, high, or critical",
    },
    {
        "table_name":        "incident_log",
        "column_name":       "resolution_duration_hrs",
        "column_definition": "Total hours elapsed from incident creation until it was resolved and closed",
    },
    # ── Finance table ────────────────────────────────────────────────────────
    {
        "table_name":        "finance",
        "column_name":       "annual_revenue",
        "column_definition": "Total revenue generated from the client over a full fiscal year",
    },
    {
        "table_name":        "finance",
        "column_name":       "contract_start_date",
        "column_definition": "Date on which the service or supply contract with the client became effective",
    },
]


# ---------------------------------------------------------------------------
# Known correct matches (source → target column_name)
# ---------------------------------------------------------------------------
# Used by the test suite to evaluate recall and precision.

EXPECTED_MATCHES = {
    # Strong semantic matches (different names, clear definitions)
    "customer_id":          "cust_ref_num",
    "first_name":           "given_name",
    "last_name":            "family_name",
    "email_address":        "contact_email",
    "phone_number":         "mobile_no",
    "date_of_birth":        "birth_date",
    "purchase_amount":      "order_value",
    "transaction_date":     "order_date",
    "product_category":     "item_category",
    "sales_rep_id":         "account_manager_id",
    "discount_percent":     "markdown_rate",
    "payment_method":       "settlement_method",
    # Support / incident — deliberately tricky names
    "ticket_id":            "incident_ref",
    "ticket_priority":      "severity_level",
    "resolution_time_hours":"resolution_duration_hrs",
    # Weak/no match (target-only columns: annual_revenue, contract_start_date)
    # CRM-only: country_code, account_status (no clear ERP counterpart)
}


# ---------------------------------------------------------------------------
# Write files
# ---------------------------------------------------------------------------

def generate():
    df_a = pd.DataFrame(CRM_DATA)
    df_b = pd.DataFrame(ERP_DATA)

    path_a = os.path.join(OUT_DIR, "source_crm.xlsx")
    path_b = os.path.join(OUT_DIR, "target_erp.xlsx")

    df_a.to_excel(path_a, index=False)
    df_b.to_excel(path_b, index=False)

    print(f"Created: {path_a}  ({len(df_a)} rows)")
    print(f"Created: {path_b}  ({len(df_b)} rows)")
    print(f"\nExpected matches defined: {len(EXPECTED_MATCHES)}")
    return path_a, path_b


if __name__ == "__main__":
    generate()
