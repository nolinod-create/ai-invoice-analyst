import io
import json
import os
import re
from typing import List, Tuple

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel
from pypdf import PdfReader

st.set_page_config(
    page_title="AI Invoice & Margin Analyst",
    page_icon="🤖",
    layout="wide",
)


class LineItem(BaseModel):
    item_name: str
    qty: float
    unit_cost: float


class InvoiceAnalysis(BaseModel):
    supplier_name: str
    invoice_number: str
    currency: str
    payment_terms: str
    risks: List[str]
    items: List[LineItem]


DEMO_INVOICE_TEXT = """
COMMERCIAL OFFER / PROFORMA INVOICE #INV-2026-0842
Supplier: EuroWood Components GmbH
Date: 2026-12-01
Currency: EUR

Line Items:
1. Oak Veneered MDF Panel 19mm (2800x2070) - Qty: 40 pcs - Unit Price: 54.50 EUR
2. Precision CNC Routing & Edge Banding - Qty: 40 pcs - Unit Price: 18.00 EUR
3. Matte Polyurethane Coating (2 layers) - Qty: 40 pcs - Unit Price: 21.50 EUR
4. Concealed Soft-Close Hinges (Set of 2) - Qty: 80 sets - Unit Price: 6.20 EUR
5. Palletizing & Express Freight to Warehouse - Qty: 1 lot - Unit Price: 340.00 EUR

Terms & Conditions:
- 70% prepayment required before production starts; 30% prior to dispatch.
- Prices exclude 20% VAT and customs brokerage fees.
- Late payment penalty: 0.5% per calendar day.
- Delivery lead time: 18 business days (subject to raw material availability; supplier is not liable for carrier delays).
"""


def get_default_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"])
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


def extract_pdf_text(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def get_available_gemini_models(client: genai.Client) -> List[str]:
    candidates = []
    skip_tokens = (
        "embedding", "imagen", "veo", "tts", "audio",
        "live", "vision", "aqa", "robotics", "computer-use", "image", "nano",
    )
    try:
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            short_name = raw_name.replace("models/", "")
            low = short_name.lower()
            if "gemini" not in low:
                continue
            if any(tok in low for tok in skip_tokens):
                continue
            actions = (
                getattr(m, "supported_actions", None)
                or getattr(m, "supported_generation_methods", None)
                or []
            )
            if actions and not any("generatecontent" in str(a).lower() for a in actions):
                continue
            candidates.append(short_name)
    except Exception:
        pass

    def priority(name: str):
        low = name.lower()
        ver_match = re.search(r"(\d+(?:\.\d+)?)", low)
        ver = float(ver_match.group(1)) if ver_match else 0.0
        is_lite = 0 if "lite" in low else 1
        is_flash = 0 if "flash" in low else 1
        is_preview = 1 if ("preview" in low or "exp" in low) else 0
        return (is_lite, is_flash, is_preview, -ver, low)

    unique = list(dict.fromkeys(candidates))
    unique.sort(key=priority)
    if not unique:
        unique = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-flash-latest"]
    return unique


def analyze_with_gemini(api_key: str, raw_text: str) -> Tuple[dict, str]:
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=15000),
    )
    prompt = f"""
You are a senior B2B procurement and financial analyst.
Extract structured data from the following supplier invoice or specification.
Rules:
1. Extract supplier_name, invoice_number, currency (e.g. EUR, USD), and payment_terms.
2. Extract all billable line items with numeric qty and unit_cost (exclude VAT from unit_cost if possible).
3. Identify 2 to 5 concrete commercial or financial risks (e.g. high prepayment, hidden fees, excluded VAT/customs, strict penalties, vague delivery liability).
4. Return concise English values.

DOCUMENT TEXT:
{raw_text[:15000]}
"""
    models_to_try = get_available_gemini_models(client)
    errors = []

    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=InvoiceAnalysis,
                    temperature=0.1,
                ),
            )
            return json.loads(response.text), model_name
        except Exception as e:
            errors.append(f"{model_name}: {e}")
            continue

    raise RuntimeError("No available Gemini model responded.\n" + "\n".join(errors[:5]))


def export_excel_report(meta: dict, df: pd.DataFrame, totals: dict) -> bytes:
    buf = io.BytesIO()
    summary_rows = [
        {"Metric": "Supplier", "Value": meta.get("supplier_name", "")},
        {"Metric": "Invoice / Offer #", "Value": meta.get("invoice_number", "")},
        {"Metric": "Currency", "Value": meta.get("currency", "EUR")},
        {"Metric": "Payment Terms", "Value": meta.get("payment_terms", "")},
        {"Metric": "Total Supplier Cost", "Value": round(totals["cost"], 2)},
        {"Metric": "Projected Net Revenue", "Value": round(totals["rev_net"], 2)},
        {"Metric": "Projected Net Profit", "Value": round(totals["profit"], 2)},
        {"Metric": "Gross Margin (%)", "Value": round(totals["margin_pct"], 2)},
        {"Metric": "Grand Total incl. VAT", "Value": round(totals["rev_gross"], 2)},
    ]
    for idx, risk in enumerate(meta.get("risks", []), start=1):
        summary_rows.append({"Metric": f"AI Risk #{idx}", "Value": risk})

    summary_df = pd.DataFrame(summary_rows)
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary_df.to_excel(writer, index=False, sheet_name="Summary & Risks")
        df.to_excel(writer, index=False, sheet_name="Line Items")
    return buf.getvalue()


st.sidebar.title("⚙ AI & Pricing Controls")
api_key = st.sidebar.text_input(
    "Gemini API Key",
    value=get_default_api_key(),
    type="password",
    help="Your key is used only for this session and is never stored.",
)
st.sidebar.divider()
markup_pct = st.sidebar.slider("Target Markup (%)", 5.0, 150.0, 35.0, 1.0)
include_vat = st.sidebar.checkbox("Include VAT (20%)", value=True)
min_margin_pct = st.sidebar.slider("Min Margin Threshold (%)", 5.0, 60.0, 22.0, 1.0)

st.title("🤖 AI Invoice & Margin Analyst")
st.caption("Upload a supplier PDF or paste text → Gemini extracts line items & hidden risks → recalculate margins & export Excel.")

if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None
if "active_model" not in st.session_state:
    st.session_state["active_model"] = ""
if "raw_text_input" not in st.session_state:
    st.session_state["raw_text_input"] = ""

col_left, col_right = st.columns([2, 1])
with col_left:
    uploaded_pdf = st.file_uploader("Upload Supplier Invoice / Spec (.PDF)", type=["pdf"])
with col_right:
    st.write("")
    st.write("")
    if st.button("📄 Load Demo Invoice", use_container_width=True):
        st.session_state["raw_text_input"] = DEMO_INVOICE_TEXT

if uploaded_pdf is not None:
    try:
        extracted = extract_pdf_text(uploaded_pdf)
        if extracted:
            st.session_state["raw_text_input"] = extracted
        else:
            st.warning("No selectable text found in PDF (it may be a scanned image).")
    except Exception as e:
        st.error(f"PDF read error: {e}")

raw_text = st.text_area(
    "Document Text (editable before AI extraction)",
    value=st.session_state["raw_text_input"],
    height=180,
    placeholder="Upload a PDF above, paste raw text here, or click 'Load Demo Invoice'...",
)
st.session_state["raw_text_input"] = raw_text

if st.button("✨ Analyze Document with Gemini AI", type="primary", use_container_width=True):
    if not api_key.strip():
        st.error("Please enter your Gemini API Key in the left sidebar.")
    elif not raw_text.strip():
        st.error("Please upload a PDF, paste text, or load the demo invoice first.")
    else:
        with st.spinner("Searching for available Gemini model and auditing document..."):
            try:
                result, used_model = analyze_with_gemini(api_key.strip(), raw_text)
                st.session_state["analysis_result"] = result
                st.session_state["active_model"] = used_model
            except Exception as e:
                st.error(f"Gemini API error: {e}")

res = st.session_state.get("analysis_result")
if res:
    st.divider()
    currency = res.get("currency", "EUR")
    if st.session_state.get("active_model"):
        st.caption(f"Active AI Model: `{st.session_state['active_model']}`")
    st.subheader("1. Document Overview & AI Risk Audit")

    m1, m2, m3 = st.columns(3)
    m1.info(f"**Supplier:** {res.get('supplier_name', 'N/A')}")
    m2.info(f"**Invoice #:** {res.get('invoice_number', 'N/A')}")
    m3.info(f"**Payment Terms:** {res.get('payment_terms', 'N/A')}")

    risks = res.get("risks", [])
    if risks:
        with st.expander(f"⚠ AI-Detected Risks ({len(risks)})", expanded=True):
            for r in risks:
                st.warning(r)

    st.subheader("2. Extracted Line Items (Editable)")
    items_df = pd.DataFrame(res.get("items", []))
    if items_df.empty:
        items_df = pd.DataFrame([{"item_name": "Sample Item", "qty": 1.0, "unit_cost": 0.0}])

    items_df = items_df.rename(
        columns={
            "item_name": "Item / Service",
            "qty": "Qty",
            "unit_cost": f"Unit Cost ({currency})",
        }
    )

    edited_df = st.data_editor(
        items_df,
        num_rows="dynamic",
        use_container_width=True,
        key="ai_items_editor",
    )

    calc_df = edited_df.copy()
    cost_col = f"Unit Cost ({currency})"
    calc_df["Qty"] = pd.to_numeric(calc_df["Qty"], errors="coerce").fillna(0.0)
    calc_df[cost_col] = pd.to_numeric(calc_df[cost_col], errors="coerce").fillna(0.0)

    vat_pct = 20.0 if include_vat else 0.0
    calc_df[f"Sell Price ({currency})"] = calc_df[cost_col] * (1 + markup_pct / 100.0)
    calc_df[f"Total Cost ({currency})"] = calc_df["Qty"] * calc_df[cost_col]
    calc_df[f"Net Revenue ({currency})"] = calc_df["Qty"] * calc_df[f"Sell Price ({currency})"]
    calc_df[f"Net Profit ({currency})"] = calc_df[f"Net Revenue ({currency})"] - calc_df[f"Total Cost ({currency})"]
    calc_df[f"Total incl. VAT ({currency})"] = calc_df[f"Net Revenue ({currency})"] * (1 + vat_pct / 100.0)

    total_cost = float(calc_df[f"Total Cost ({currency})"].sum())
    rev_net = float(calc_df[f"Net Revenue ({currency})"].sum())
    profit = rev_net - total_cost
    margin_pct = (profit / rev_net * 100.0) if rev_net > 0 else 0.0
    rev_gross = rev_net * (1 + vat_pct / 100.0)
    passed = margin_pct >= min_margin_pct

    st.subheader("3. Financial Summary")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Supplier Cost", f"{total_cost:,.2f} {currency}")
    k2.metric("Projected Revenue", f"{rev_net:,.2f} {currency}")
    k3.metric("Gross Margin", f"{margin_pct:.1f}%", delta=f"{margin_pct - min_margin_pct:+.1f}% vs target")
    k4.metric("Deal Status", "APPROVED ✓" if passed else "BELOW TARGET ✕")

    if not passed:
        st.error(f"Gross margin ({margin_pct:.1f}%) is below threshold ({min_margin_pct:.1f}%). Increase markup in the sidebar.")

    st.bar_chart(calc_df.set_index("Item / Service")[[f"Total Cost ({currency})", f"Net Profit ({currency})"]])

    totals = {
        "cost": total_cost,
        "rev_net": rev_net,
        "profit": profit,
        "margin_pct": margin_pct,
        "rev_gross": rev_gross,
    }
    st.download_button(
        label="📗 Download Full AI Audit & Margin Report (.XLSX)",
        data=export_excel_report(res, calc_df, totals),
        file_name="ai_invoice_analysis.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
        type="primary",
    )