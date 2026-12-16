"""
Trade Finance Document Intelligence Platform  (v1.2.0)
======================================================
Single-file Streamlit application. Agents: OCR, Document Classification,
Contract Matching, Discrepancy Detection, Review (human-in-the-loop).

Run:
    streamlit run app.py            # launch dashboard (auto live demo)
    python app.py                   # same, auto-launches Streamlit
    python app.py --selftest        # headless test suite (CI exit code)

Changelog v1.2.0
----------------
* FIX: Analytics KeyError "['index -- streamlit-generated'] not in index".
  Root cause: st.bar_chart() received MultiIndex Series from
  DataFrame.value_counts(); Streamlit's internal index reset desynced.
  All analytics charts now use explicit-column, RangeIndex DataFrames
  rendered through Altair with explicit x/y encodings — the fragile
  st.bar_chart index path is gone entirely.
* NEW: analytics_frames() / analytics_charts() pure helpers + 2 regression
  tests (chart-data shape, chart compilation incl. empty-findings case).
  Self-test suite now 16 checks.
* NEW: "Harbor Command Center" art direction — deep-harbor navy shell,
  cyan/teal signal accents, crane-amber + signal-red semantics, paper-white
  document/chart cards, neon stage pipeline, custom scrollbars, live status
  ribbon. Rules now re-run the portfolio instantly on every widget change.
* FIX: B/L quantity delta now renders red for shortfalls (delta_color normal).

Changelog v1.1.0
----------------
* FIX: documents INSERT had 9 placeholders for an 8-column table. All
  INSERTs use explicit column lists; automatic non-destructive schema
  migration; UI-safe persistence; persist/migration regression tests.

Design notes
------------
* Synthetic-first: deterministic seeded trade cases, rendered document
  specimens, simulated OCR confidences. Real uploads use PaddleOCR when
  installed, or PDF text extraction (pypdfium2), or manual entry.
* Storage: SQLite audit trail (PostgreSQL DDL provided in the Docs tab).
* Governance: NO automated financial approval. Every case requires an
  explicit human sign-off; all actions are audited.
* Rules are inspired by UCP 600 / ISBP 745 for education and demo purposes
  and are NOT legal or banking advice.
"""
from __future__ import annotations

import argparse
import difflib
import io
import json
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

try:
    import cv2
except Exception:  # pragma: no cover - optional at runtime
    cv2 = None
try:
    import pypdfium2 as pdfium
except Exception:  # pragma: no cover
    pdfium = None

import importlib.util

PADDLE_AVAILABLE = importlib.util.find_spec("paddleocr") is not None

__version__ = "1.2.0"
DB_PATH = Path.cwd() / "trade_finance_audit.db"
APP_TITLE = "Trade Finance Document Intelligence"
HUMAN_BANNER = "HUMAN REVIEW REQUIRED — this system never approves payments automatically."

# ---------------------------------------------------------------------------
# Harbor Command Center palette (subject-derived: night harbor, container
# teal, crane amber, signal red, manifest paper)
# ---------------------------------------------------------------------------
PAL = {
    "abyss": "#050d1a", "harbor": "#0a1626", "surface": "#0e1f33", "overlay": "#12283f",
    "cyan": "#22d3ee", "teal": "#14b8a6", "blue": "#3b82f6", "amber": "#ffb020",
    "red": "#ff5d5d", "green": "#34d399", "magenta": "#e879f9", "gold": "#ffd84d",
    "paper": "#f6f9fc", "ink": "#16283c", "text": "#e6f1ff", "muted": "#8fa9c4",
}

# ---------------------------------------------------------------------------
# Metadata catalogs
# ---------------------------------------------------------------------------
DOC_LABELS: dict[str, str] = {
    "invoice": "Commercial Invoice",
    "bill_of_lading": "Bill of Lading",
    "packing_list": "Packing List",
    "certificate_of_origin": "Certificate of Origin",
    "insurance_certificate": "Insurance Certificate",
    "letter_of_credit": "Letter of Credit",
}

RULE_META: dict[str, dict[str, str]] = {
    "TF-Q01": {"name": "Quantity consistency", "severity": "critical",
               "ucp": "UCP 600 Art. 14(d)", "desc": "Invoice, packing list and B/L quantities must not conflict."},
    "TF-A01": {"name": "Amount within L/C tolerance", "severity": "major",
               "ucp": "UCP 600 Art. 18(b)", "desc": "Invoice amount must not exceed L/C amount plus tolerance."},
    "TF-A02": {"name": "Invoice arithmetic", "severity": "major",
               "ucp": "ISBP 745 C12", "desc": "Quantity x unit price must equal the stated invoice total."},
    "TF-C01": {"name": "Currency consistency", "severity": "critical",
               "ucp": "UCP 600 Art. 18(a)(iii)", "desc": "Documents must be in the L/C currency."},
    "TF-D01": {"name": "Latest shipment date", "severity": "critical",
               "ucp": "UCP 600 Art. 20(a)(ii)", "desc": "On-board date must not exceed the latest shipment date."},
    "TF-D02": {"name": "Presentation period / expiry", "severity": "critical",
               "ucp": "UCP 600 Art. 14(c)", "desc": "Presentation within the allowed period and before expiry."},
    "TF-D03": {"name": "Invoice date logic", "severity": "minor",
               "ucp": "ISBP 745 C10", "desc": "Invoice date should not be later than the latest shipment date."},
    "TF-P01": {"name": "Port consistency", "severity": "major",
               "ucp": "UCP 600 Art. 20(a)(iii)", "desc": "Ports of loading/discharge must match the L/C."},
    "TF-N01": {"name": "Party name consistency", "severity": "major",
               "ucp": "UCP 600 Art. 14(d)", "desc": "Beneficiary/applicant names must match (fuzzy threshold)."},
    "TF-G01": {"name": "Goods description", "severity": "minor",
               "ucp": "UCP 600 Art. 18(c)", "desc": "Invoice goods description must mirror the L/C."},
    "TF-R01": {"name": "Required documents present", "severity": "major",
               "ucp": "UCP 600 Art. 14(a)", "desc": "All documents required by the L/C must be presented."},
    "TF-I01": {"name": "Insurance coverage", "severity": "major",
               "ucp": "UCP 600 Art. 28(f)(ii)", "desc": "CIF/CIP: coverage at least 110% of invoice value."},
    "TF-B01": {"name": "B/L clauses", "severity": "major",
               "ucp": "UCP 600 Art. 20 / 26", "desc": "Clean-on-board notation and correct freight term."},
    "TF-M01": {"name": "Document linkage", "severity": "major",
               "ucp": "Internal control", "desc": "Every document must reference the L/C or shipment."},
}

CLASS_KEYWORDS: dict[str, list[str]] = {
    "invoice": ["commercial invoice", "invoice no", "unit price", "total amount"],
    "bill_of_lading": ["bill of lading", "clean on board", "port of loading", "vessel"],
    "packing_list": ["packing list", "gross weight", "net weight"],
    "certificate_of_origin": ["certificate of origin", "chamber of commerce", "country of origin"],
    "insurance_certificate": ["insurance certificate", "marine cargo", "coverage amount"],
    "letter_of_credit": ["irrevocable documentary credit", "letter of credit", "ucp 600", "issuing bank"],
}

FIELD_LABELS: dict[str, str] = {
    "invoice_number": "Invoice No.", "invoice_date": "Invoice Date",
    "lc_number": "L/C Number", "shipment_ref": "Shipment Ref.",
    "beneficiary": "Beneficiary", "applicant": "Applicant",
    "currency": "Currency", "quantity": "Quantity", "unit": "Unit",
    "unit_price": "Unit Price", "total_amount": "Total Amount",
    "goods": "Goods Description", "port_loading": "Port of Loading",
    "port_discharge": "Port of Discharge", "incoterm": "Incoterm",
    "packing_number": "Packing List No.", "doc_date": "Date",
    "gross_weight": "Gross Weight (kg)", "net_weight": "Net Weight (kg)",
    "bl_number": "B/L No.", "bl_date": "On-Board Date", "shipper": "Shipper",
    "consignee": "Consignee", "notify": "Notify Party", "vessel": "Vessel / Voyage",
    "freight_term": "Freight Term", "coo_number": "Certificate No.",
    "exporter": "Exporter", "origin": "Country of Origin",
    "policy_number": "Policy No.", "insured": "Insured", "coverage_amount": "Coverage Amount",
    "voyage": "Voyage Insured", "issue_date": "Issue Date", "amount": "L/C Amount",
    "tolerance_pct": "Tolerance (%)", "latest_shipment": "Latest Shipment Date",
    "expiry_date": "Expiry Date", "presentation_days": "Presentation Period (days)",
    "partial_allowed": "Partial Shipments", "issuing_bank": "Issuing Bank",
    "advising_bank": "Advising Bank", "presentation_date": "Presentation Date",
}

SEVERITY_COLOR = {"critical": "#ff5d5d", "major": "#ffb020", "minor": "#ffd84d", "info": "#5aa2ff"}
SEVERITY_EMOJI = {"critical": "🔴", "major": "🟠", "minor": "🟡", "info": "🔵"}
AGENT_ORDER = ["OCR Agent", "Classification Agent", "Contract Matching Agent",
               "Discrepancy Detection Agent", "Review Agent"]
AGENT_ICON = {"OCR Agent": "🔍", "Classification Agent": "🗂️", "Contract Matching Agent": "🔗",
              "Discrepancy Detection Agent": "⚖️", "Review Agent": "🧑‍⚖️"}
AGENT_HUES = ["#0891b2", "#2563eb", "#7c3aed", "#dc2626", "#059669"]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class FieldValue:
    """A single extracted field with an OCR confidence and layout bbox."""
    value: Any
    confidence: float = 0.0
    bbox: Optional[tuple[int, int, int, int]] = None


@dataclass
class Document:
    """A trade document (synthetic specimen or user upload)."""
    doc_id: str
    case_id: str
    doc_type: str
    number: str
    doc_date: date
    fields: dict[str, FieldValue]
    raw_text: str
    image_bytes: bytes = b""
    classified_as: str = ""
    class_confidence: float = 0.0
    ocr_engine: str = "synthetic-sim"
    source: str = "synthetic"

    def mean_confidence(self) -> float:
        vals = [f.confidence for f in self.fields.values()]
        return round(float(np.mean(vals)), 3) if vals else 0.0


@dataclass
class TradeCase:
    """A letter-of-credit presentation: contract truth + presented documents."""
    case_id: str
    scenario: str
    lc_number: str
    contract_ref: str
    applicant: str
    beneficiary: str
    issuing_bank: str
    advising_bank: str
    lc_amount: float
    currency: str
    tolerance_pct: float
    issue_date: date
    latest_shipment: date
    expiry_date: date
    presentation_date: date
    presentation_days: int
    incoterm: str
    port_loading: str
    port_discharge: str
    goods: str
    partial_allowed: bool
    required_docs: list[str]
    quantity: int
    unit_price: float
    unit: str
    documents: list[Document] = field(default_factory=list)
    injected: list[str] = field(default_factory=list)  # ground-truth rule ids


@dataclass
class Finding:
    """An explainable discrepancy with document references and confidence."""
    finding_id: str
    case_id: str
    rule_id: str
    title: str
    severity: str
    explanation: str
    refs: list[str]
    confidence: float
    ucp: str
    status: str = "open"   # open | accepted | waived | false_positive
    note: str = ""


@dataclass
class RuleConfig:
    """Configurable rule engine parameters (sidebar-driven, applied live)."""
    enabled: dict[str, bool]
    qty_tolerance_units: int = 0
    arithmetic_tolerance_pct: float = 0.5
    name_fuzzy_threshold: float = 0.92
    goods_overlap_threshold: float = 0.60
    insurance_min_ratio: float = 1.10


@dataclass
class CaseResult:
    """Output of the agent pipeline for one case."""
    findings: list[Finding]
    events: list[dict[str, str]]
    latency_ms: dict[str, float]
    links: list[dict[str, Any]]
    recommendation: str
    processed_at: str


def default_rule_config() -> RuleConfig:
    return RuleConfig(enabled={rid: True for rid in RULE_META})


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fmt(v: Any) -> str:
    """Human formatting for field values."""
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, bool):
        return "ALLOWED" if v else "NOT ALLOWED"
    if isinstance(v, float):
        return f"{v:,.2f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


@lru_cache(maxsize=16)
def _font(size: int, bold: bool = False) -> Any:
    """Cross-platform font loader (Windows Arial -> DejaVu -> Pillow default)."""
    names = ["arialbd.ttf" if bold else "arial.ttf",
             "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def fv(doc: Optional[Document], key: str) -> Optional[FieldValue]:
    return doc.fields.get(key) if doc else None


def fval(doc: Optional[Document], key: str, default: Any = None) -> Any:
    f = fv(doc, key)
    return f.value if f is not None else default


def docs_of(case: TradeCase, dtype: str) -> list[Document]:
    return [d for d in case.documents if d.doc_type == dtype]


def primary(case: TradeCase, dtype: str) -> Optional[Document]:
    ds = docs_of(case, dtype)
    return ds[0] if ds else None


def field_conf(docs: list[Optional[Document]], keys: list[str]) -> float:
    """Finding confidence = min confidence of the fields it relies on."""
    vals = [fv(d, k).confidence for d in docs for k in keys
            if d is not None and fv(d, k) is not None]
    return round(min(vals), 3) if vals else 0.99


# ---------------------------------------------------------------------------
# Synthetic portfolio generation (deterministic)
# ---------------------------------------------------------------------------
def _mk_doc(case_id: str, dtype: str, number: str, doc_date: date,
            pairs: dict[str, Any]) -> Document:
    fields = {k: FieldValue(value=v) for k, v in pairs.items()}
    lines = [DOC_LABELS[dtype].upper(), f"Document No: {number}"]
    lines += [f"{FIELD_LABELS.get(k, k)}: {fmt(v)}" for k, v in pairs.items()]
    if dtype == "bill_of_lading":
        lines.append("CLEAN ON BOARD — shipped in apparent good order and condition.")
    if dtype == "letter_of_credit":
        lines.append("IRREVOCABLE DOCUMENTARY CREDIT — SUBJECT TO UCP 600.")
    if dtype == "certificate_of_origin":
        lines.append("Certified by the Chamber of Commerce.")
    if dtype == "insurance_certificate":
        lines.append("MARINE CARGO RISKS — Institute Cargo Clauses (A).")
    return Document(doc_id=f"{case_id}:{dtype}:{number}", case_id=case_id,
                    doc_type=dtype, number=number, doc_date=doc_date,
                    fields=fields, raw_text="\n".join(lines))


def generate_portfolio(seed: int) -> list[TradeCase]:
    """Build 8 deterministic cases covering clean + 7 discrepancy scenarios."""
    rng = random.Random(f"portfolio:{seed}")
    base = dict(
        applicant="Meridian Home Goods GmbH, Hamburg, Germany",
        beneficiary="Shenzhen Everbright Textiles Co., Ltd.",
        issuing_bank="Hanseatic Trade Bank AG",
        advising_bank="Bank of China, Shenzhen Branch",
        goods="100% cotton woven bath towels, 70x140 cm, item TW-7014",
        port_loading="Shenzhen (Yantian), CN", port_discharge="Hamburg, DE",
        incoterm="CIF Hamburg", currency="USD", unit="cartons",
        quantity=1200, unit_price=24.50, lc_amount=29400.00, tolerance_pct=5.0,
        issue_date=date(2026, 11, 2), latest_shipment=date(2026, 12, 5),
        expiry_date=date(2026, 12, 26), presentation_date=date(2026, 12, 14),
        presentation_days=21, bl_date=date(2026, 12, 3),
        invoice_date=date(2026, 11, 28), partial_allowed=False,
    )
    scenarios: list[dict[str, Any]] = [
        {"case_id": "TF-2026-0042", "scenario": "Quantity mismatch (flagship demo)",
         "bl_quantity": 1080, "injected": ["TF-Q01"]},
        {"case_id": "TF-2026-0038", "scenario": "Fully compliant presentation",
         "injected": []},
        {"case_id": "TF-2026-0051", "scenario": "L/C overdrawn beyond tolerance",
         "quantity": 1320, "injected": ["TF-A01"]},
        {"case_id": "TF-2026-0047", "scenario": "Late shipment + expiry breach",
         "bl_date": date(2026, 12, 9), "presentation_date": date(2026, 12, 30),
         "injected": ["TF-D01", "TF-D02"]},
        {"case_id": "TF-2026-0055", "scenario": "Currency mismatch (EUR vs USD)",
         "doc_currency": "EUR", "injected": ["TF-C01"]},
        {"case_id": "TF-2026-0060", "scenario": "Beneficiary name + discharge port",
         "inv_beneficiary": "Everbright Textile (SZ) Co., Ltd.",
         "bl_discharge": "Rotterdam, NL", "injected": ["TF-N01", "TF-P01"]},
        {"case_id": "TF-2026-0063", "scenario": "Missing C/O + under-insured (CIF)",
         "drop_coo": True, "coverage": 29400.00, "injected": ["TF-R01", "TF-I01"]},
        {"case_id": "TF-2026-0067", "scenario": "Invoice arithmetic error",
         "inv_total": 28900.00, "injected": ["TF-A02"]},
    ]
    cases: list[TradeCase] = []
    for i, sc in enumerate(scenarios):
        p = {**base, **{k: v for k, v in sc.items() if k in base}}
        cid = sc["case_id"]
        suffix = cid.split("-")[-1]
        lc_no = f"LC-HKB-2026-{suffix}"
        ship_ref = f"SHP-2026-{suffix}"
        qty = int(sc.get("quantity", p["quantity"]))
        price = float(p["unit_price"])
        total = float(sc.get("inv_total", round(qty * price, 2)))
        cur = sc.get("doc_currency", p["currency"])
        coverage = float(sc.get("coverage", round(total * 1.10, 2)))
        inv_ben = sc.get("inv_beneficiary", p["beneficiary"])
        bl_qty = int(sc.get("bl_quantity", qty))
        bl_dis = sc.get("bl_discharge", p["port_discharge"])
        short_goods = "Cotton bath towels TW-7014"
        common = {"lc_number": lc_no, "shipment_ref": ship_ref}
        req = ["invoice", "bill_of_lading", "packing_list", "certificate_of_origin"]
        if p["incoterm"].split()[0] in ("CIF", "CIP"):
            req.append("insurance_certificate")
        case = TradeCase(
            case_id=cid, scenario=sc["scenario"], lc_number=lc_no,
            contract_ref=f"CTR-MHG-{suffix}", applicant=p["applicant"],
            beneficiary=p["beneficiary"], issuing_bank=p["issuing_bank"],
            advising_bank=p["advising_bank"], lc_amount=float(p["lc_amount"]),
            currency=p["currency"], tolerance_pct=float(p["tolerance_pct"]),
            issue_date=p["issue_date"], latest_shipment=p["latest_shipment"],
            expiry_date=p["expiry_date"], presentation_date=p["presentation_date"],
            presentation_days=int(p["presentation_days"]), incoterm=p["incoterm"],
            port_loading=p["port_loading"], port_discharge=p["port_discharge"],
            goods=p["goods"], partial_allowed=bool(p["partial_allowed"]),
            required_docs=req, quantity=qty, unit_price=price, unit=p["unit"],
            injected=list(sc["injected"]),
        )
        d = p["invoice_date"]
        case.documents.append(_mk_doc(cid, "invoice", f"INV-EXP-2026-{1100+i}", d, {
            **common, "invoice_number": f"INV-EXP-2026-{1100+i}", "invoice_date": d,
            "beneficiary": inv_ben, "applicant": p["applicant"], "currency": cur,
            "quantity": qty, "unit": p["unit"], "unit_price": price,
            "total_amount": total, "goods": p["goods"],
            "port_loading": p["port_loading"], "port_discharge": p["port_discharge"],
            "incoterm": p["incoterm"]}))
        case.documents.append(_mk_doc(cid, "bill_of_lading", f"BL-COSU-77{1200+i}", p["bl_date"], {
            **common, "bl_number": f"BL-COSU-77{1200+i}", "bl_date": p["bl_date"],
            "shipper": p["beneficiary"], "consignee": f"To order of {p['issuing_bank']}",
            "notify": p["applicant"], "vessel": f"MV Northern Star / V.{20+i}E",
            "port_loading": p["port_loading"], "port_discharge": bl_dis,
            "quantity": bl_qty, "unit": p["unit"], "freight_term": "FREIGHT PREPAID",
            "goods": short_goods}))
        case.documents.append(_mk_doc(cid, "packing_list", f"PL-2026-{1100+i}", d, {
            **common, "packing_number": f"PL-2026-{1100+i}", "doc_date": d,
            "quantity": qty, "unit": p["unit"],
            "gross_weight": round(qty * 18.5, 1), "net_weight": round(qty * 16.8, 1),
            "goods": short_goods}))
        if not sc.get("drop_coo"):
            case.documents.append(_mk_doc(cid, "certificate_of_origin", f"COO-SZ-{5500+i}", d, {
                **common, "coo_number": f"COO-SZ-{5500+i}", "doc_date": d,
                "exporter": p["beneficiary"], "origin": "China", "goods": short_goods}))
        if "insurance_certificate" in req:
            case.documents.append(_mk_doc(cid, "insurance_certificate", f"INS-MAR-99{300+i}", d, {
                **common, "policy_number": f"INS-MAR-99{300+i}", "doc_date": d,
                "insured": p["beneficiary"], "currency": cur,
                "coverage_amount": coverage,
                "voyage": f"{p['port_loading']} to {p['port_discharge']}"}))
        case.documents.append(_mk_doc(cid, "letter_of_credit", lc_no, p["issue_date"], {
            "lc_number": lc_no, "issue_date": p["issue_date"],
            "applicant": p["applicant"], "beneficiary": p["beneficiary"],
            "issuing_bank": p["issuing_bank"], "advising_bank": p["advising_bank"],
            "amount": p["lc_amount"], "currency": p["currency"],
            "tolerance_pct": p["tolerance_pct"], "latest_shipment": p["latest_shipment"],
            "expiry_date": p["expiry_date"], "presentation_days": p["presentation_days"],
            "incoterm": p["incoterm"], "port_loading": p["port_loading"],
            "port_discharge": p["port_discharge"], "goods": p["goods"],
            "partial_allowed": p["partial_allowed"], "shipment_ref": ship_ref}))
        # deterministic vessel-variation noise kept out of rule-relevant fields
        _ = rng.random()
        cases.append(case)
    return cases


# ---------------------------------------------------------------------------
# Document rendering + OCR visualization (Pillow / OpenCV)
# ---------------------------------------------------------------------------
def render_document(doc: Document) -> tuple[Image.Image, dict[str, tuple[int, int, int, int]]]:
    """Render a synthetic specimen image; return image + per-field bboxes."""
    w, h = 700, 940
    img = Image.new("RGB", (w, h), "#fdfdf8")
    dr = ImageDraw.Draw(img)
    accent = {"invoice": "#1f6f8b", "bill_of_lading": "#2e5d34",
              "packing_list": "#6b4f9e", "certificate_of_origin": "#8b5a1f",
              "insurance_certificate": "#7a1f4d", "letter_of_credit": "#12355b"
              }.get(doc.doc_type, "#333333")
    dr.rectangle([0, 0, w, 86], fill=accent)
    dr.text((28, 18), DOC_LABELS.get(doc.doc_type, doc.doc_type).upper(),
            font=_font(26, True), fill="white")
    dr.text((28, 54), f"No. {doc.number}   ·   {doc.doc_date.isoformat()}",
            font=_font(15), fill="#e8f0f6")
    boxes: dict[str, tuple[int, int, int, int]] = {}
    y = 112
    f_lab, f_val = _font(14), _font(15)
    for key, f in doc.fields.items():
        if y > h - 120:
            break
        label = FIELD_LABELS.get(key, key.replace("_", " ").title())
        value = fmt(f.value)
        dr.text((30, y), label, font=f_lab, fill="#667788")
        dr.text((268, y), value[:72], font=f_val, fill="#1a1a1a")
        tw = dr.textlength(value[:72], font=f_val)
        boxes[key] = (266, y - 3, int(268 + tw + 4), y + 19)
        dr.line([28, y + 25, w - 28, y + 25], fill="#e2e2d8", width=1)
        y += 31
    dr.text((30, h - 96), "Authorized signature: ______________________",
            font=_font(14), fill="#445566")
    dr.rectangle([w - 218, h - 104, w - 30, h - 34], outline="#b03030", width=2)
    dr.text((w - 206, h - 92), "SYNTHETIC SPECIMEN", font=_font(14, True), fill="#b03030")
    dr.text((w - 206, h - 68), "FOR DEVELOPMENT ONLY", font=_font(12), fill="#b03030")
    wm = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(wm).text((90, h * 0.44), "SYNTHETIC SPECIMEN",
                            font=_font(52, True), fill=(200, 60, 60, 36))
    wm = wm.rotate(24, expand=False)
    return Image.alpha_composite(img.convert("RGBA"), wm).convert("RGB"), boxes


def overlay_ocr(doc: Document) -> Image.Image:
    """Draw confidence-colored OCR boxes over the document image."""
    img = Image.open(io.BytesIO(doc.image_bytes)).convert("RGB")
    if cv2 is not None:
        arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        for key, f in doc.fields.items():
            if not f.bbox:
                continue
            x0, y0, x1, y1 = f.bbox
            c = f.confidence
            bgr = (67, 160, 46) if c >= 0.93 else (0, 140, 224) if c >= 0.85 else (69, 69, 214)
            cv2.rectangle(arr, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), bgr, 2)
            cv2.putText(arr, f"{c:.2f}", (x1 + 6, y1 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, bgr, 1, cv2.LINE_AA)
        return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(img)
    for key, f in doc.fields.items():
        if f.bbox:
            col = "#2ea043" if f.confidence >= 0.93 else "#e08a00" if f.confidence >= 0.85 else "#d64545"
            dr.rectangle(f.bbox, outline=col, width=2)
    return img


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------
def classify_text(text: str) -> tuple[str, float]:
    """Keyword-scoring document classifier (works on synthetic + real text)."""
    t = text.lower()
    scores = {k: sum(1 for kw in kws if kw in t) / len(kws) for k, kws in CLASS_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    total = sum(scores.values())
    if total <= 0:
        return "unknown", 0.0
    return best, round(scores[best] / total, 3)


def ocr_agent(case: TradeCase) -> list[dict[str, str]]:
    """Render specimens, assign seeded per-field confidences and bboxes."""
    events = []
    for doc in case.documents:
        if doc.source != "synthetic":
            events.append({"ts": now_iso(), "agent": "OCR Agent",
                           "msg": f"{DOC_LABELS.get(doc.doc_type, doc.doc_type)} {doc.number}: "
                                  f"upload already extracted via {doc.ocr_engine}."})
            continue
        img, boxes = render_document(doc)
        for key, f in doc.fields.items():
            r = random.Random(f"{doc.doc_id}:{key}")
            base = 0.965 if key in ("quantity", "total_amount", "currency", "bl_date") else 0.94
            f.confidence = round(min(0.999, max(0.78, r.gauss(base, 0.045))), 3)
            f.bbox = boxes.get(key)
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        doc.image_bytes = buf.getvalue()
        doc.ocr_engine = "synthetic-sim"
        events.append({"ts": now_iso(), "agent": "OCR Agent",
                       "msg": f"Extracted {len(doc.fields)} fields from "
                              f"{DOC_LABELS[doc.doc_type]} {doc.number} "
                              f"(mean conf {doc.mean_confidence():.3f})."})
    return events


def classification_agent(case: TradeCase) -> list[dict[str, str]]:
    ok = 0
    for doc in case.documents:
        doc.classified_as, doc.class_confidence = classify_text(doc.raw_text)
        ok += int(doc.classified_as == doc.doc_type)
    return [{"ts": now_iso(), "agent": "Classification Agent",
             "msg": f"Classified {ok}/{len(case.documents)} documents by layout-text signature."}]


def matching_agent(case: TradeCase) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    links = []
    for doc in case.documents:
        lc_ok = fval(doc, "lc_number") == case.lc_number
        ref_ok = fval(doc, "shipment_ref") == f"SHP-2026-{case.case_id.split('-')[-1]}"
        links.append({"Document": f"{DOC_LABELS.get(doc.doc_type, doc.doc_type)} {doc.number}",
                      "L/C match": "✅" if lc_ok else "—",
                      "Shipment ref match": "✅" if ref_ok else "—",
                      "Link confidence": 1.0 if (lc_ok or ref_ok) else 0.55})
    unlinked = sum(1 for l in links if l["Link confidence"] < 1.0)
    return links, [{"ts": now_iso(), "agent": "Contract Matching Agent",
                    "msg": f"Linked {len(links) - unlinked}/{len(links)} documents to "
                           f"{case.lc_number} / contract {case.contract_ref}."}]


def _mk(case: TradeCase, rule_id: str, explanation: str, refs: list[str],
        confidence: float, seq: int, severity: Optional[str] = None) -> Finding:
    meta = RULE_META[rule_id]
    return Finding(finding_id=f"{case.case_id}-{rule_id}-{seq}", case_id=case.case_id,
                   rule_id=rule_id, title=meta["name"],
                   severity=severity or meta["severity"], explanation=explanation,
                   refs=refs, confidence=confidence, ucp=meta["ucp"])


def r_quantity(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    inv = primary(case, "invoice")
    if inv is None or fv(inv, "quantity") is None:
        return []
    out, iq = [], int(fval(inv, "quantity"))
    for dtype in ("bill_of_lading", "packing_list"):
        for d in docs_of(case, dtype):
            q = fval(d, "quantity")
            if q is None:
                continue
            diff = abs(int(q) - iq)
            if diff > cfg.qty_tolerance_units:
                out.append(_mk(case, "TF-Q01",
                    f"Invoice states {iq:,} {case.unit} but {DOC_LABELS[dtype]} {d.number} "
                    f"states {int(q):,} {case.unit} (difference {diff:,}, tolerance "
                    f"{cfg.qty_tolerance_units}). Conflicting quantity data across documents.",
                    [f"Invoice {inv.number} · quantity = {iq:,} {case.unit}",
                     f"{DOC_LABELS[dtype]} {d.number} · quantity = {int(q):,} {case.unit}"],
                    field_conf([inv, d], ["quantity"]), len(out)))
    return out


def r_amount(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    out = []
    allowed = case.lc_amount * (1 + case.tolerance_pct / 100.0)
    for inv in docs_of(case, "invoice"):
        if fval(inv, "currency") != case.currency or fv(inv, "total_amount") is None:
            continue  # currency conflicts are handled by TF-C01
        total = float(fval(inv, "total_amount"))
        if total > allowed + 1e-6:
            over = (total / case.lc_amount - 1) * 100
            sev = "critical" if over > 10.0 + 1e-9 else "major"
            out.append(_mk(case, "TF-A01",
                f"Invoice total {case.currency} {total:,.2f} exceeds the L/C drawing limit "
                f"{case.currency} {allowed:,.2f} (L/C {case.lc_amount:,.2f} + "
                f"{case.tolerance_pct:.1f}% tolerance). Overdrawn by {over:.2f}%.",
                [f"Invoice {inv.number} · total = {total:,.2f}",
                 f"L/C {case.lc_number} · amount = {case.lc_amount:,.2f} ±{case.tolerance_pct:.1f}%"],
                field_conf([inv], ["total_amount"]), len(out), sev))
    return out


def r_arith(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    out = []
    for inv in docs_of(case, "invoice"):
        q, p, t = fval(inv, "quantity"), fval(inv, "unit_price"), fval(inv, "total_amount")
        if None in (q, p, t):
            continue
        expected = float(q) * float(p)
        if abs(float(t) - expected) > expected * cfg.arithmetic_tolerance_pct / 100.0 + 1e-6:
            out.append(_mk(case, "TF-A02",
                f"{int(q):,} × {float(p):,.2f} = {expected:,.2f}, but the invoice states "
                f"{float(t):,.2f}. Arithmetic inconsistency beyond "
                f"{cfg.arithmetic_tolerance_pct:.2f}% tolerance.",
                [f"Invoice {inv.number} · qty {int(q):,} × price {float(p):,.2f} ≠ total {float(t):,.2f}"],
                field_conf([inv], ["quantity", "unit_price", "total_amount"]), len(out)))
    return out


def r_currency(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    bad, refs, dlist = [], [], []
    for dtype in ("invoice", "insurance_certificate"):
        for d in docs_of(case, dtype):
            c = fval(d, "currency")
            if c is not None and c != case.currency:
                bad.append(d)
                refs.append(f"{DOC_LABELS[dtype]} {d.number} · currency = {c}")
                dlist.append(d)
    if not bad:
        return []
    refs.append(f"L/C {case.lc_number} · currency = {case.currency}")
    return [_mk(case, "TF-C01",
                f"{len(bad)} document(s) are denominated in a currency other than the L/C "
                f"currency ({case.currency}). Amount checks against the L/C are suspended "
                f"until currency is resolved.", refs,
                field_conf(dlist, ["currency"]), 0)]


def r_ship_date(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    out = []
    for bl in docs_of(case, "bill_of_lading"):
        d = fval(bl, "bl_date")
        if isinstance(d, date) and d > case.latest_shipment:
            out.append(_mk(case, "TF-D01",
                f"On-board date {d.isoformat()} is later than the L/C latest shipment "
                f"date {case.latest_shipment.isoformat()} "
                f"({(d - case.latest_shipment).days} day(s) late).",
                [f"B/L {bl.number} · on-board = {d.isoformat()}",
                 f"L/C {case.lc_number} · latest shipment = {case.latest_shipment.isoformat()}"],
                field_conf([bl], ["bl_date"]), len(out)))
    return out


def r_presentation(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    bl = primary(case, "bill_of_lading")
    bl_date = fval(bl, "bl_date", case.latest_shipment)
    pres = case.presentation_date
    reasons, refs = [], [f"Presentation date = {pres.isoformat()}"]
    if pres > case.expiry_date:
        reasons.append(f"after L/C expiry {case.expiry_date.isoformat()}")
        refs.append(f"L/C {case.lc_number} · expiry = {case.expiry_date.isoformat()}")
    if isinstance(bl_date, date) and pres > bl_date + timedelta(days=case.presentation_days):
        reasons.append(f"more than {case.presentation_days} days after on-board date {bl_date.isoformat()}")
        refs.append(f"B/L {bl.number if bl else '—'} · on-board = {bl_date.isoformat()}")
    if not reasons:
        return []
    return [_mk(case, "TF-D02", "Presentation is " + " and ".join(reasons) + ".",
                refs, field_conf([bl], ["bl_date"]), 0)]


def r_invoice_date(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    out = []
    for inv in docs_of(case, "invoice"):
        d = fval(inv, "invoice_date")
        if isinstance(d, date) and d > case.latest_shipment:
            out.append(_mk(case, "TF-D03",
                f"Invoice date {d.isoformat()} is later than the latest shipment date "
                f"{case.latest_shipment.isoformat()}.",
                [f"Invoice {inv.number} · date = {d.isoformat()}"],
                field_conf([inv], ["invoice_date"]), len(out)))
    return out


def r_ports(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    out = []
    for bl in docs_of(case, "bill_of_lading"):
        for key, truth in (("port_loading", case.port_loading), ("port_discharge", case.port_discharge)):
            v = fval(bl, key)
            if v is not None and str(v).strip().lower() != truth.strip().lower():
                out.append(_mk(case, "TF-P01",
                    f"{FIELD_LABELS[key]} on B/L {bl.number} is '{v}' but the L/C "
                    f"requires '{truth}'.",
                    [f"B/L {bl.number} · {FIELD_LABELS[key]} = {v}",
                     f"L/C {case.lc_number} · {FIELD_LABELS[key]} = {truth}"],
                    field_conf([bl], [key]), len(out)))
    return out


def r_names(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    out = []
    for inv in docs_of(case, "invoice"):
        name = fval(inv, "beneficiary")
        if name is None:
            continue
        ratio = difflib.SequenceMatcher(None, str(name).lower(), case.beneficiary.lower()).ratio()
        if ratio < cfg.name_fuzzy_threshold:
            sev = "major" if ratio < 0.85 else "minor"
            out.append(_mk(case, "TF-N01",
                f"Invoice beneficiary '{name}' differs from L/C beneficiary "
                f"'{case.beneficiary}' (similarity {ratio:.2f} < threshold "
                f"{cfg.name_fuzzy_threshold:.2f}).",
                [f"Invoice {inv.number} · beneficiary = {name}",
                 f"L/C {case.lc_number} · beneficiary = {case.beneficiary}"],
                field_conf([inv], ["beneficiary"]), len(out), sev))
    return out


def r_goods(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    inv = primary(case, "invoice")
    g = fval(inv, "goods")
    if g is None:
        return []
    stop = {"the", "of", "and", "a", "an", "cm", "item"}
    lc_tokens = set(re.findall(r"[a-z0-9%]+", case.goods.lower())) - stop
    inv_tokens = set(re.findall(r"[a-z0-9%]+", str(g).lower())) - stop
    overlap = len(lc_tokens & inv_tokens) / max(1, len(lc_tokens))
    if overlap < cfg.goods_overlap_threshold:
        return [_mk(case, "TF-G01",
            f"Invoice goods description mirrors only {overlap:.0%} of L/C goods tokens "
            f"(threshold {cfg.goods_overlap_threshold:.0%}). Under UCP 600 Art. 18(c) the "
            f"invoice description must correspond with the credit.",
            [f"Invoice {inv.number} · goods = {g}", f"L/C {case.lc_number} · goods = {case.goods}"],
            field_conf([inv], ["goods"]), 0)]
    return []


def r_required(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    present = {d.doc_type for d in case.documents}
    missing = [t for t in case.required_docs if t not in present]
    if not missing:
        return []
    return [_mk(case, "TF-R01",
        "Missing required document(s): " + ", ".join(DOC_LABELS[m] for m in missing) + ".",
        [f"L/C {case.lc_number} · requires {len(case.required_docs)} document types",
         "Missing: " + ", ".join(DOC_LABELS[m] for m in missing)], 0.99, 0)]


def r_insurance(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    if case.incoterm.split()[0] not in ("CIF", "CIP"):
        return []
    ins, inv = primary(case, "insurance_certificate"), primary(case, "invoice")
    if ins is None or inv is None:
        return []  # absence handled by TF-R01
    cov, total, cur = fval(ins, "coverage_amount"), fval(inv, "total_amount"), fval(inv, "currency")
    if None in (cov, total) or fval(ins, "currency") != cur:
        return []
    required = float(total) * cfg.insurance_min_ratio
    if float(cov) + 1e-6 < required:
        return [_mk(case, "TF-I01",
            f"Coverage {cur} {float(cov):,.2f} is below the required "
            f"{cfg.insurance_min_ratio:.0%} of invoice value "
            f"({cur} {required:,.2f}) for {case.incoterm}.",
            [f"Insurance {ins.number} · coverage = {float(cov):,.2f}",
             f"Invoice {inv.number} · value = {float(total):,.2f}"],
            field_conf([ins, inv], ["coverage_amount", "total_amount"]), 0)]
    return []


def r_bl_clauses(case: TradeCase, cfg: RuleConfig) -> list[Finding]:
    out = []
    expected_freight = "FREIGHT PREPAID" if case.incoterm.split()[0] in ("CIF", "CFR", "CIP", "CPT") else "FREIGHT COLLECT"
    for bl in docs_of(case, "bill_of_lading"):
        problems = []
        if "clean on board" not in bl.raw_text.lower():
            problems.append("missing CLEAN ON BOARD notation")
        ft = fval(bl, "freight_term")
        if ft is not None and str(ft).upper() != expected_freight:
            problems.append(f"freight term '{ft}' but {case.incoterm} implies '{expected_freight}'")
        if problems:
            out.append(_mk(case, "TF-B01",
                f"B/L {bl.number}: " + "; ".join(problems) + ".",
                [f"B/L {bl.number} · clauses"], field_conf([bl], ["freight_term"]), len(out)))
    return out


def r_linkage(case: TradeCase, cfg: RuleConfig, links: list[dict[str, Any]]) -> list[Finding]:
    bad = [l["Document"] for l in links if l["Link confidence"] < 1.0]
    if not bad:
        return []
    return [_mk(case, "TF-M01",
        "Document(s) not traceable to the L/C or shipment reference: " + ", ".join(bad) + ".",
        bad + [f"L/C {case.lc_number}"], 0.99, 0)]


RULE_FUNCS: dict[str, Callable[[TradeCase, RuleConfig], list[Finding]]] = {
    "TF-Q01": r_quantity, "TF-A01": r_amount, "TF-A02": r_arith, "TF-C01": r_currency,
    "TF-D01": r_ship_date, "TF-D02": r_presentation, "TF-D03": r_invoice_date,
    "TF-P01": r_ports, "TF-N01": r_names, "TF-G01": r_goods, "TF-R01": r_required,
    "TF-I01": r_insurance, "TF-B01": r_bl_clauses,
}


def discrepancy_agent(case: TradeCase, cfg: RuleConfig,
                      links: list[dict[str, Any]]) -> tuple[list[Finding], list[dict[str, str]]]:
    findings: list[Finding] = []
    for rid, fn in RULE_FUNCS.items():
        if cfg.enabled.get(rid, True):
            findings.extend(fn(case, cfg))
    if cfg.enabled.get("TF-M01", True):
        findings.extend(r_linkage(case, cfg, links))
    events = [{"ts": now_iso(), "agent": "Discrepancy Detection Agent",
               "msg": f"Evaluated {sum(cfg.enabled.values())} rules → {len(findings)} finding(s)."}]
    for f in findings:
        events.append({"ts": now_iso(), "agent": "Discrepancy Detection Agent",
                       "msg": f"{SEVERITY_EMOJI[f.severity]} {f.rule_id} {f.title} "
                              f"(conf {f.confidence:.2f}) — {f.explanation}"})
    return findings, events


def review_agent(findings: list[Finding]) -> tuple[str, list[dict[str, str]]]:
    sev = {f.severity for f in findings}
    if "critical" in sev:
        rec = "DO NOT HONOUR — critical discrepancies pending human decision."
    elif "major" in sev:
        rec = "HOLD — resolve major discrepancies or obtain applicant waiver (human decision)."
    elif findings:
        rec = "REVIEW — minor discrepancies noted; human reviewer decides."
    else:
        rec = "COMPLIANT PRESENTATION — ready for human sign-off (no auto-approval)."
    return rec, [{"ts": now_iso(), "agent": "Review Agent",
                  "msg": f"Exception report drafted. Recommendation: {rec}"}]


def process_case(case: TradeCase, cfg: RuleConfig) -> CaseResult:
    """Run the full 5-agent pipeline with real per-agent latency measurement."""
    events: list[dict[str, str]] = []
    latency: dict[str, float] = {}
    t = time.perf_counter(); events += ocr_agent(case)
    latency["OCR Agent"] = round((time.perf_counter() - t) * 1000, 2)
    t = time.perf_counter(); events += classification_agent(case)
    latency["Classification Agent"] = round((time.perf_counter() - t) * 1000, 2)
    t = time.perf_counter(); links, ev = matching_agent(case); events += ev
    latency["Contract Matching Agent"] = round((time.perf_counter() - t) * 1000, 2)
    t = time.perf_counter(); findings, ev = discrepancy_agent(case, cfg, links); events += ev
    latency["Discrepancy Detection Agent"] = round((time.perf_counter() - t) * 1000, 2)
    t = time.perf_counter(); rec, ev = review_agent(findings); events += ev
    latency["Review Agent"] = round((time.perf_counter() - t) * 1000, 2)
    return CaseResult(findings, events, latency, links, rec, now_iso())


# ---------------------------------------------------------------------------
# Evaluation vs injected ground truth
# ---------------------------------------------------------------------------
def evaluate_detection(cases: list[TradeCase], results: dict[str, CaseResult]) -> dict[str, Any]:
    tp = fp = fn = 0
    rows = []
    for c in cases:
        expected, detected = set(c.injected), {f.rule_id for f in results[c.case_id].findings}
        t, p, n = len(expected & detected), len(detected - expected), len(expected - detected)
        tp += t; fp += p; fn += n
        rows.append({"Case": c.case_id, "Scenario": c.scenario,
                     "Injected": ", ".join(sorted(expected)) or "—",
                     "Detected": ", ".join(sorted(detected)) or "—",
                     "TP": t, "FP": p, "FN": n})
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": f1, "detail": pd.DataFrame(rows)}


# ---------------------------------------------------------------------------
# Analytics chart data + Altair specs  (v1.2.0 KeyError fix)
# ---------------------------------------------------------------------------
def analytics_frames(cases: list[TradeCase],
                     results: dict[str, CaseResult]) -> dict[str, pd.DataFrame]:
    """Build chart inputs as explicit-column, RangeIndex DataFrames.

    Never pass MultiIndex Series (DataFrame.value_counts()) to Streamlit
    chart helpers — that triggered KeyError 'index -- streamlit-generated'.
    """
    frows = [f for r in results.values() for f in r.findings]
    rc = pd.Series([f.rule_id for f in frows], dtype="object").value_counts()
    rules = pd.DataFrame({"Rule": rc.index.astype(str), "Findings": rc.to_numpy(dtype=int)})
    sc = pd.Series([f.severity for f in frows], dtype="object").value_counts()
    order = [s for s in ("critical", "major", "minor", "info") if s in sc.index]
    severity = pd.DataFrame({"Severity": order, "Findings": [int(sc[s]) for s in order]})
    latency = pd.DataFrame({
        "Agent": AGENT_ORDER,
        "Total ms": [round(sum(r.latency_ms.get(a, 0.0) for r in results.values()), 1)
                     for a in AGENT_ORDER]})
    confs = [f.confidence for c in cases for d in c.documents for f in d.fields.values()]
    edges = np.arange(0.75, 1.05, 0.05)
    hist = np.histogram(confs, bins=edges)[0] if confs else np.zeros(len(edges) - 1, dtype=int)
    confidence = pd.DataFrame({
        "Confidence bin": [f"{x:.2f}–{x + 0.05:.2f}" for x in edges[:-1]],
        "Fields": hist})
    return {"rules": rules, "severity": severity, "latency": latency, "confidence": confidence}


_AXIS_STYLE = dict(labelColor="#3b556e", titleColor="#12355b", gridColor="#dbe7f0",
                   domainColor="#9db4cc", labelFontSize=11, titleFontSize=12)


def _chart_base(chart: alt.Chart) -> alt.Chart:
    return (chart.properties(height=250)
            .configure_view(stroke=None)
            .configure_axis(**_AXIS_STYLE)
            .configure_legend(labelColor="#3b556e", titleColor="#12355b"))


def analytics_charts(fr: dict[str, pd.DataFrame]) -> dict[str, alt.Chart]:
    """Altair specs with explicit encodings — no Streamlit index rewriting."""
    rules = _chart_base(
        alt.Chart(fr["rules"]).mark_bar(color="#0891b2", cornerRadius=3).encode(
            x=alt.X("Rule:N", sort="-y", axis=alt.Axis(labelAngle=0, title="Rule")),
            y=alt.Y("Findings:Q", title="Findings"),
            tooltip=["Rule", "Findings"]))
    severity = _chart_base(
        alt.Chart(fr["severity"]).mark_bar(cornerRadius=3).encode(
            x=alt.X("Severity:N", sort=["critical", "major", "minor", "info"],
                    axis=alt.Axis(labelAngle=0, title="Severity")),
            y=alt.Y("Findings:Q", title="Findings"),
            color=alt.Color("Severity:N",
                            scale=alt.Scale(domain=["critical", "major", "minor", "info"],
                                            range=["#dc2626", "#d97706", "#ca8a04", "#2563eb"]),
                            legend=None),
            tooltip=["Severity", "Findings"]))
    latency = _chart_base(
        alt.Chart(fr["latency"]).mark_bar(cornerRadius=3).encode(
            x=alt.X("Agent:N", sort=AGENT_ORDER,
                    axis=alt.Axis(labelAngle=-16, title="Agent")),
            y=alt.Y("Total ms:Q", title="Total ms (portfolio)"),
            color=alt.Color("Agent:N",
                            scale=alt.Scale(domain=AGENT_ORDER, range=AGENT_HUES),
                            legend=None),
            tooltip=["Agent", "Total ms"]))
    confidence = _chart_base(
        alt.Chart(fr["confidence"]).mark_bar(color="#c026d3", cornerRadius=3).encode(
            x=alt.X("Confidence bin:N", sort=list(fr["confidence"]["Confidence bin"]),
                    axis=alt.Axis(labelAngle=0, title="Field confidence")),
            y=alt.Y("Fields:Q", title="Fields"),
            tooltip=["Confidence bin", "Fields"]))
    return {"rules": rules, "severity": severity, "latency": latency, "confidence": confidence}


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def report_md(case: TradeCase, res: CaseResult, signoff: Optional[dict[str, str]]) -> str:
    lines = [f"# Trade Finance Verification Report — {case.case_id}",
             f"*Generated {now_iso()} · {APP_TITLE} v{__version__}*", "",
             f"> ⚠️ **{HUMAN_BANNER}**", "",
             "## 1. Presentation summary",
             f"- Scenario: **{case.scenario}**", f"- L/C: `{case.lc_number}` ({case.issuing_bank})",
             f"- Contract: `{case.contract_ref}` · Shipment: `{case.case_id}`",
             f"- Applicant: {case.applicant}", f"- Beneficiary: {case.beneficiary}",
             f"- L/C amount: **{case.currency} {case.lc_amount:,.2f}** ±{case.tolerance_pct:.1f}%",
             f"- Incoterm: {case.incoterm} · {case.port_loading} → {case.port_discharge}",
             f"- Latest shipment: {case.latest_shipment} · Expiry: {case.expiry_date} · "
             f"Presented: {case.presentation_date}", "",
             "## 2. Documents presented",
             "| Type | Number | Date | Classified as | Mean OCR confidence | Source |",
             "|---|---|---|---|---|---|"]
    for d in case.documents:
        lines.append(f"| {DOC_LABELS.get(d.doc_type, d.doc_type)} | {d.number} | {d.doc_date} | "
                     f"{d.classified_as} ({d.class_confidence:.2f}) | {d.mean_confidence():.3f} | {d.source} |")
    lines += ["", "## 3. Discrepancy findings",
              f"**Recommendation:** {res.recommendation}", ""]
    if not res.findings:
        lines.append("No discrepancies detected by the enabled rule set.")
    for f in res.findings:
        lines += [f"### {SEVERITY_EMOJI[f.severity]} {f.rule_id} — {f.title} "
                  f"({f.severity.upper()}, confidence {f.confidence:.2f})",
                  f"- **Explanation:** {f.explanation}",
                  f"- **Reference:** {f.ucp}",
                  f"- **Review status:** {f.status}" + (f" — {f.note}" if f.note else "")]
        lines += [f"- {r}" for r in f.refs]
        lines.append("")
    lines += ["## 4. Human review", ""]
    if signoff:
        lines += [f"- Reviewer: **{signoff['reviewer']}**",
                  f"- Decision: **{signoff['decision']}**",
                  f"- Notes: {signoff.get('notes', '')}", f"- Signed at: {signoff['ts']}"]
    else:
        lines.append("**PENDING — HUMAN REVIEW REQUIRED.** No financial approval has been issued.")
    lines += ["", "---", "*Rule set inspired by UCP 600 / ISBP 745 for demonstration; "
              "not legal or banking advice. Synthetic data unless explicitly uploaded.*"]
    return "\n".join(lines)


def report_json(case: TradeCase, res: CaseResult, signoff: Optional[dict[str, str]]) -> str:
    def default(o: Any) -> Any:
        if isinstance(o, (date, datetime)):
            return o.isoformat()
        raise TypeError(f"unserializable {type(o)}")
    payload = {"case": {k: v for k, v in asdict(case).items() if k != "documents"},
               "documents": [{k: v for k, v in asdict(d).items() if k != "image_bytes"}
                             for d in case.documents],
               "findings": [asdict(f) for f in res.findings],
               "latency_ms": res.latency_ms, "recommendation": res.recommendation,
               "signoff": signoff, "human_review_required": True,
               "app_version": __version__, "generated_at": now_iso()}
    return json.dumps(payload, indent=2, default=default)


def findings_df(res: CaseResult) -> pd.DataFrame:
    return pd.DataFrame([{"Rule": f.rule_id, "Finding": f.title,
                          "Severity": f"{SEVERITY_EMOJI[f.severity]} {f.severity}",
                          "Confidence": f.confidence, "Status": f.status,
                          "Reference": f.ucp, "Explanation": f.explanation}
                         for f in res.findings])


# ---------------------------------------------------------------------------
# Demo recording (animated GIF built from the actual run)
# ---------------------------------------------------------------------------
def _gif_frame(title: str, subtitle: str, body: list[str], progress: float,
               highlight: int = -1, alert: str = "") -> Image.Image:
    w, h = 960, 540
    img = Image.new("RGB", (w, h), "#0e1a2b")
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, w, 74], fill="#12355b")
    dr.text((24, 16), "TRADE FINANCE DOCUMENT INTELLIGENCE — LIVE DEMO",
            font=_font(20, True), fill="#7fd4e8")
    dr.text((24, 92), title, font=_font(26, True), fill="white")
    dr.text((24, 128), subtitle, font=_font(15), fill="#9db4cc")
    x = 24
    for i, agent in enumerate(AGENT_ORDER):
        col = "#2ea043" if i < highlight else "#e0a800" if i == highlight else "#33475e"
        dr.rounded_rectangle([x, 162, x + 176, 196], 8, fill=col)
        dr.text((x + 10, 170), agent.replace(" Agent", ""), font=_font(13, True), fill="white")
        x += 186
    y = 224
    for line in body[:9]:
        dr.text((28, y), line[:96], font=_font(16), fill="#dbe7f3")
        y += 28
    if alert:
        dr.rounded_rectangle([24, h - 108, w - 24, h - 56], 10, fill="#5b1f1f", outline="#ff6b6b", width=2)
        dr.text((40, h - 94), alert[:100], font=_font(17, True), fill="#ffb3b3")
    dr.rectangle([24, h - 34, w - 24, h - 20], fill="#22344a")
    dr.rectangle([24, h - 34, 24 + int((w - 48) * progress), h - 20], fill="#37b6d3")
    return img


def build_demo_gif(case: TradeCase, res: CaseResult) -> bytes:
    frames: list[Image.Image] = []
    frames.append(_gif_frame("Mission: verify a documentary-credit presentation",
                             f"{case.case_id} · {case.scenario} · L/C {case.lc_number}",
                             [f"Beneficiary: {case.beneficiary}",
                              f"Applicant:   {case.applicant}",
                              f"L/C amount:  {case.currency} {case.lc_amount:,.2f} ±{case.tolerance_pct:.1f}%",
                              f"Route: {case.port_loading} -> {case.port_discharge}",
                              "", "Synthetic specimens · deterministic seed · fully offline"],
                             0.02))
    for i, agent in enumerate(AGENT_ORDER):
        evs = [e["msg"] for e in res.events if e["agent"] == agent]
        body = evs[:7] if evs else ["(no events)"]
        frames.append(_gif_frame(f"{AGENT_ICON[agent]} {agent}",
                                 f"Measured latency: {res.latency_ms.get(agent, 0):.1f} ms",
                                 body, (i + 1) / 6, highlight=i))
    inv, bl = primary(case, "invoice"), primary(case, "bill_of_lading")
    if inv and bl:
        iq, bq = fval(inv, "quantity", 0), fval(bl, "quantity", 0)
        cmp_body = [f"INVOICE  {inv.number}", f"   quantity = {fmt(iq)} {case.unit}", "",
                    f"BILL OF LADING  {bl.number}", f"   quantity = {fmt(bq)} {case.unit}", "",
                    f"DELTA = {int(iq) - int(bq):+,} {case.unit}"]
        frames.append(_gif_frame("Cross-document comparison", "Contract Matching Agent linked both documents",
                                 cmp_body, 0.86, highlight=3))
        frames.append(_gif_frame("Cross-document comparison", "Discrepancy Detection Agent · rule TF-Q01",
                                 cmp_body, 0.92, highlight=3,
                                 alert=f"DISCREPANCY TF-Q01: quantity conflict {fmt(iq)} vs {fmt(bq)} {case.unit}"))
    f0 = res.findings[0] if res.findings else None
    report_body = ([f"{f0.rule_id} — {f0.title}  [{f0.severity.upper()}]",
                    f"Confidence: {f0.confidence:.2f} · Reference: {f0.ucp}"] +
                   [f"· {r}" for r in f0.refs]) if f0 else ["No discrepancies detected."]
    frames.append(_gif_frame("Exception report generated", res.recommendation,
                             report_body + ["", HUMAN_BANNER], 0.97, highlight=4))
    frames.append(_gif_frame("Interactive dashboard ready",
                             "Review findings · waive/accept · sign off · export report · audit trail",
                             ["streamlit run app.py", "Upload real PDFs/images · configure rules · replay simulation",
                              "SQLite audit history · PostgreSQL-ready schema · self-test suite"],
                             1.0, highlight=5))
    seq = [frames[0]] + [f for f in frames[1:] for _ in range(2)]
    buf = io.BytesIO()
    seq[0].save(buf, format="GIF", save_all=True, append_images=seq[1:],
                duration=480, loop=0, optimize=True)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# SQLite persistence + audit  (explicit columns + schema migration)
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS cases(case_id TEXT PRIMARY KEY, lc_number TEXT, scenario TEXT,
  currency TEXT, lc_amount REAL, recommendation TEXT, seed INTEGER, created_at TEXT);
CREATE TABLE IF NOT EXISTS documents(doc_id TEXT PRIMARY KEY, case_id TEXT, doc_type TEXT,
  number TEXT, doc_date TEXT, ocr_engine TEXT, mean_confidence REAL, source TEXT);
CREATE TABLE IF NOT EXISTS findings(finding_id TEXT PRIMARY KEY, case_id TEXT, rule_id TEXT,
  severity TEXT, title TEXT, confidence REAL, status TEXT, note TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT,
  reviewer TEXT, decision TEXT, notes TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS metrics(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT,
  case_id TEXT, agent TEXT, latency_ms REAL);
CREATE TABLE IF NOT EXISTS audit_log(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT,
  actor TEXT, action TEXT, detail TEXT);
"""

EXPECTED_COLUMNS: dict[str, list[str]] = {
    "cases": ["case_id", "lc_number", "scenario", "currency", "lc_amount",
              "recommendation", "seed", "created_at"],
    "documents": ["doc_id", "case_id", "doc_type", "number", "doc_date",
                  "ocr_engine", "mean_confidence", "source"],
    "findings": ["finding_id", "case_id", "rule_id", "severity", "title",
                 "confidence", "status", "note", "created_at"],
    "reviews": ["id", "case_id", "reviewer", "decision", "notes", "created_at"],
    "metrics": ["id", "ts", "case_id", "agent", "latency_ms"],
    "audit_log": ["id", "ts", "actor", "action", "detail"],
}


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create missing tables; non-destructively migrate mismatched layouts."""
    conn.executescript(SCHEMA)
    for table, cols in EXPECTED_COLUMNS.items():
        actual = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        if actual and actual != cols:
            legacy = f"{table}_legacy_{int(time.time())}"
            conn.execute(f"ALTER TABLE {table} RENAME TO {legacy}")
            conn.executescript(SCHEMA)
            common = [c for c in cols if c in actual]
            if common:
                collist = ", ".join(common)
                conn.execute(f"INSERT INTO {table}({collist}) "
                             f"SELECT {collist} FROM {legacy}")
    conn.commit()


def db_connect(path: Optional[Path] = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path or DB_PATH))
    _ensure_schema(conn)
    return conn


def log_audit(action: str, detail: str, actor: str = "system",
              path: Optional[Path] = None) -> None:
    """Append an audit row. Never raises into the UI (stderr fallback)."""
    try:
        with closing(db_connect(path)) as c:
            c.execute("INSERT INTO audit_log(ts, actor, action, detail) VALUES(?,?,?,?)",
                      (now_iso(), actor, action, detail))
            c.commit()
    except sqlite3.Error as e:  # pragma: no cover - defensive
        print(f"[audit fallback] {action}: {detail} ({e})", file=sys.stderr)


def persist_case(case: TradeCase, res: CaseResult, seed: int,
                 path: Optional[Path] = None) -> None:
    """Persist one processed case. ALL inserts use explicit column lists."""
    with closing(db_connect(path)) as c:
        c.execute(
            "INSERT OR REPLACE INTO cases(case_id, lc_number, scenario, currency,"
            " lc_amount, recommendation, seed, created_at) VALUES(?,?,?,?,?,?,?,?)",
            (case.case_id, case.lc_number, case.scenario, case.currency,
             case.lc_amount, res.recommendation, seed, now_iso()))
        c.execute("DELETE FROM documents WHERE case_id=?", (case.case_id,))
        c.execute("DELETE FROM findings WHERE case_id=?", (case.case_id,))
        c.execute("DELETE FROM metrics WHERE case_id=?", (case.case_id,))
        for d in case.documents:
            c.execute(
                "INSERT OR REPLACE INTO documents(doc_id, case_id, doc_type, number,"
                " doc_date, ocr_engine, mean_confidence, source) VALUES(?,?,?,?,?,?,?,?)",
                (d.doc_id, case.case_id, d.doc_type, d.number, d.doc_date.isoformat(),
                 d.ocr_engine, d.mean_confidence(), d.source))
        for f in res.findings:
            c.execute(
                "INSERT OR REPLACE INTO findings(finding_id, case_id, rule_id, severity,"
                " title, confidence, status, note, created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (f.finding_id, case.case_id, f.rule_id, f.severity, f.title,
                 f.confidence, f.status, f.note, now_iso()))
        for agent, ms in res.latency_ms.items():
            c.execute("INSERT INTO metrics(ts, case_id, agent, latency_ms) VALUES(?,?,?,?)",
                      (now_iso(), case.case_id, agent, ms))
        c.commit()


def persist_safe(case: TradeCase, res: CaseResult, seed: int) -> bool:
    """UI wrapper: a persistence failure must never blank the dashboard."""
    try:
        persist_case(case, res, seed)
        return True
    except sqlite3.Error as e:
        st.warning(f"⚠️ Audit persistence skipped for {case.case_id}: {e}. "
                   "Results remain available in this session.")
        return False


def read_table(name: str, path: Optional[Path] = None) -> pd.DataFrame:
    if name not in EXPECTED_COLUMNS:
        return pd.DataFrame()
    with closing(db_connect(path)) as c:
        return pd.read_sql_query(f"SELECT * FROM {name}", c)


def purge_old(days: int, path: Optional[Path] = None) -> int:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    with closing(db_connect(path)) as c:
        n = c.execute("DELETE FROM audit_log WHERE ts < ?", (cutoff,)).rowcount
        n += c.execute("DELETE FROM metrics WHERE ts < ?", (cutoff,)).rowcount
        c.commit()
    log_audit("retention_purge", f"Removed {n} rows older than {days} day(s).", path=path)
    return n


# ---------------------------------------------------------------------------
# Upload handling (real documents)
# ---------------------------------------------------------------------------
DATE_FORMATS = ["%Y-%m-%d", "%d %b %Y", "%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y", "%B %d, %Y"]


def parse_date(s: str) -> Optional[date]:
    for f in DATE_FORMATS:
        try:
            return datetime.strptime(s.strip(), f).date()
        except ValueError:
            continue
    return None


def load_upload(data: bytes, filename: str) -> tuple[Optional[Image.Image], str, str]:
    """Return (page image, extracted text, engine label). Honest fallbacks."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        if pdfium is None:
            return None, "", "unavailable (install pypdfium2)"
        pdf = pdfium.PdfDocument(data)
        try:
            page = pdf[0]
            img = page.render(scale=2.0).to_pil().convert("RGB")
            tp = page.get_textpage()
            try:
                text = tp.get_text_range() or ""
            finally:
                tp.close()
            return img, text, "pdf-text (pypdfium2)"
        finally:
            pdf.close()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return img, "", "image (no text layer)"


@lru_cache(maxsize=1)
def get_paddle():  # pragma: no cover - optional heavy dependency
    from paddleocr import PaddleOCR
    try:
        return PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    except TypeError:
        return PaddleOCR(lang="en")


def run_paddle(img: Image.Image) -> tuple[str, float]:  # pragma: no cover
    engine = get_paddle()
    arr = np.array(img)
    try:
        result = engine.ocr(arr, cls=True)
    except Exception:
        result = engine.predict(arr)
    texts: list[str] = []
    confs: list[float] = []
    if isinstance(result, list) and result and isinstance(result[0], dict):
        d = result[0]
        texts = list(d.get("rec_texts", []))
        confs = [float(x) for x in d.get("rec_scores", [])]
    else:
        for line in ((result[0] if result else None) or []):
            try:
                txt, conf = line[1][0], float(line[1][1])
                texts.append(txt); confs.append(conf)
            except Exception:
                continue
    return "\n".join(texts), (float(np.mean(confs)) if confs else 0.0)


def regex_extract(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m = re.search(r"invoice\s*(?:no|number|#)[.:\s]*([A-Z0-9\-/]+)", text, re.I)
    if m:
        out["invoice_number"] = m.group(1)
    m = re.search(r"(?:total|amount)[^\nA-Z0-9]*([A-Z]{3})?\s*([\d,]+\.?\d*)", text, re.I)
    if m:
        if m.group(1):
            out["currency"] = m.group(1).upper()
        try:
            out["total_amount"] = float(m.group(2).replace(",", ""))
        except ValueError:
            pass
    m = re.search(r"(?:quantity|qty)[.:\s]*([\d,]+)", text, re.I)
    if m:
        try:
            out["quantity"] = int(m.group(1).replace(",", ""))
        except ValueError:
            pass
    for m in re.finditer(r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}[/.]\d{1,2}[/.]\d{4}|\d{1,2} [A-Za-z]{3} \d{4})\b", text):
        d = parse_date(m.group(1))
        if d:
            out["invoice_date"] = d
            break
    m = re.search(r"\b(USD|EUR|GBP|CNY|JPY|INR|AED)\b", text)
    if m and "currency" not in out:
        out["currency"] = m.group(1)
    return out


# ---------------------------------------------------------------------------
# Self-test suite (pure, headless-safe) — 16 checks
# ---------------------------------------------------------------------------
def run_selftests() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    def check(name: str, fn: Callable[[], None]) -> None:
        t = time.perf_counter()
        try:
            fn()
            ok, detail = True, "passed"
        except AssertionError as e:
            ok, detail = False, str(e) or "assertion failed"
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        results.append({"Test": name, "Result": "✅ PASS" if ok else "❌ FAIL",
                        "Detail": detail, "ms": round((time.perf_counter() - t) * 1000, 1)})

    cfg = default_rule_config()
    cases = {c.case_id: c for c in generate_portfolio(42)}
    processed = {cid: process_case(c, cfg) for cid, c in cases.items()}
    flag = cases["TF-2026-0042"]

    def t_flagship():
        ids = {f.rule_id for f in processed[flag.case_id].findings}
        assert ids == {"TF-Q01"}, f"expected only TF-Q01, got {ids}"
        assert processed[flag.case_id].findings[0].severity == "critical"

    def t_clean():
        assert not processed["TF-2026-0038"].findings, "clean case produced findings"

    def t_amount_boundary():
        c = cases["TF-2026-0038"]
        inv = primary(c, "invoice")
        allowed = c.lc_amount * (1 + c.tolerance_pct / 100)
        inv.fields["total_amount"].value = allowed
        assert not r_amount(c, cfg), "boundary amount flagged"
        inv.fields["total_amount"].value = allowed + 0.01
        assert r_amount(c, cfg), "overdrawn amount not flagged"
        inv.fields["total_amount"].value = 29400.00

    def t_currency():
        assert any(f.rule_id == "TF-C01" for f in processed["TF-2026-0055"].findings)

    def t_dates():
        c = cases["TF-2026-0038"]
        bl = primary(c, "bill_of_lading")
        bl.fields["bl_date"].value = c.latest_shipment
        assert not r_ship_date(c, cfg), "boundary shipment date flagged"
        bl.fields["bl_date"].value = c.latest_shipment + timedelta(days=1)
        assert r_ship_date(c, cfg), "late shipment not flagged"
        bl.fields["bl_date"].value = date(2026, 12, 3)

    def t_arith():
        assert any(f.rule_id == "TF-A02" for f in processed["TF-2026-0067"].findings)

    def t_classification():
        for c in cases.values():
            for d in c.documents:
                assert d.classified_as == d.doc_type, f"misclassified {d.doc_id}"

    def t_determinism():
        a = generate_portfolio(123)[0]
        b = generate_portfolio(123)[0]
        assert fval(primary(a, "invoice"), "total_amount") == fval(primary(b, "invoice"), "total_amount")
        assert a.documents[0].fields["quantity"].value == b.documents[0].fields["quantity"].value

    def t_fuzzy():
        r = difflib.SequenceMatcher(None, "everbright textile (sz) co., ltd.",
                                    "shenzhen everbright textiles co., ltd.").ratio()
        assert r < cfg.name_fuzzy_threshold

    def t_detection_metrics():
        ev = evaluate_detection(list(cases.values()), processed)
        assert ev["fn"] == 0 and ev["fp"] == 0, f"FN={ev['fn']} FP={ev['fp']}"
        assert ev["f1"] == 1.0

    def t_gif():
        data = build_demo_gif(flag, processed[flag.case_id])
        assert data[:4] == b"GIF8" and len(data) > 10000

    def t_db_roundtrip():
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.db"
            with closing(db_connect(p)) as c:
                c.execute("INSERT INTO audit_log(ts, actor, action, detail) VALUES('t','a','x','d')")
                c.commit()
                n = c.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
            assert n == 1

    def t_persist_roundtrip():
        """REGRESSION v1.1.0: documents INSERT column-count bug."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rt.db"
            persist_case(flag, processed[flag.case_id], 42, path=p)
            docs = read_table("documents", path=p)
            assert len(docs) == len(flag.documents), "documents rows lost"
            fnd = read_table("findings", path=p)
            assert len(fnd) == len(processed[flag.case_id].findings), "findings rows lost"
            met = read_table("metrics", path=p)
            assert len(met) == len(AGENT_ORDER), "expected one metric row per agent"
            with closing(db_connect(p)) as c:
                ncols = len(c.execute("PRAGMA table_info(documents)").fetchall())
            assert ncols == 8, f"documents table has {ncols} columns, expected 8"

    def t_schema_migration():
        """REGRESSION v1.1.0: old 9-column documents layout auto-migrates."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "old.db"
            conn = sqlite3.connect(str(p))
            try:
                conn.execute("CREATE TABLE documents(doc_id TEXT, case_id TEXT, doc_type TEXT,"
                             " number TEXT, doc_date TEXT, ocr_engine TEXT, mean_confidence REAL,"
                             " source TEXT, extra_col TEXT)")
                conn.execute("INSERT INTO documents VALUES('d1','c1','invoice','N1',"
                             "'2026-01-01','sim',0.9,'synthetic','x')")
                conn.commit()
            finally:
                conn.close()
            with closing(db_connect(p)) as c:
                rows = c.execute("SELECT doc_id, source FROM documents").fetchall()
                legacy = c.execute("SELECT name FROM sqlite_master WHERE name LIKE"
                                   " 'documents_legacy_%'").fetchall()
            assert rows == [("d1", "synthetic")], "data lost during migration"
            assert legacy, "legacy table not preserved"

    def t_analytics_frames():
        """REGRESSION v1.2.0: chart inputs must be plain RangeIndex frames."""
        fr = analytics_frames(list(cases.values()), processed)
        assert set(fr) == {"rules", "severity", "latency", "confidence"}
        for name, df in fr.items():
            assert isinstance(df.index, pd.RangeIndex), f"{name} index not RangeIndex"
            assert not isinstance(df.columns, pd.MultiIndex), f"{name} MultiIndex columns"
        assert list(fr["rules"].columns) == ["Rule", "Findings"]
        assert list(fr["severity"].columns) == ["Severity", "Findings"]
        assert list(fr["latency"].columns) == ["Agent", "Total ms"]
        assert list(fr["confidence"].columns) == ["Confidence bin", "Fields"]
        assert len(fr["latency"]) == len(AGENT_ORDER)
        assert int(fr["rules"]["Findings"].sum()) == sum(len(r.findings) for r in processed.values())
        assert len(fr["confidence"]) == 5

    def t_analytics_charts():
        """REGRESSION v1.2.0: Altair specs compile, incl. empty-findings case."""
        fr = analytics_frames(list(cases.values()), processed)
        for name, chart in analytics_charts(fr).items():
            spec = chart.to_dict()
            assert "data" in spec or "layer" in spec, f"{name} spec missing data"
        clean_only = {cid: processed[cid] for cid in ("TF-2026-0038",)}
        fr_empty = analytics_frames([cases["TF-2026-0038"]], clean_only)
        assert fr_empty["rules"].empty and fr_empty["severity"].empty
        for name, chart in analytics_charts(fr_empty).items():
            chart.to_dict()  # must not raise on empty data

    def t_report():
        md = report_md(flag, processed[flag.case_id], None)
        assert "HUMAN REVIEW REQUIRED" in md and "TF-Q01" in md

    for name, fn in [("Flagship quantity mismatch detected", t_flagship),
                     ("Clean case yields zero findings", t_clean),
                     ("Amount tolerance boundary math", t_amount_boundary),
                     ("Currency mismatch rule fires", t_currency),
                     ("Shipment date boundary logic", t_dates),
                     ("Invoice arithmetic rule fires", t_arith),
                     ("All documents classified correctly", t_classification),
                     ("Deterministic generation (same seed)", t_determinism),
                     ("Fuzzy name similarity below threshold", t_fuzzy),
                     ("Detection precision/recall/F1 = 1.0 vs truth", t_detection_metrics),
                     ("Demo GIF builder produces valid GIF", t_gif),
                     ("SQLite audit roundtrip", t_db_roundtrip),
                     ("Persist case roundtrip (v1.1 regression)", t_persist_roundtrip),
                     ("Legacy schema auto-migration (v1.1 regression)", t_schema_migration),
                     ("Analytics frames are chart-safe (v1.2 regression)", t_analytics_frames),
                     ("Analytics Altair specs compile (v1.2 regression)", t_analytics_charts),
                     ("Report contains findings + human-review banner", t_report)]:
        check(name, fn)
    return results


# ---------------------------------------------------------------------------
# UI: Harbor Command Center visual language
# ---------------------------------------------------------------------------
def inject_css() -> None:
    st.markdown("""
    <style>
      :root {
        --abyss:#050d1a; --harbor:#0a1626; --surface:#0e1f33; --overlay:#12283f;
        --cyan:#22d3ee; --teal:#14b8a6; --blue:#3b82f6; --amber:#ffb020;
        --red:#ff5d5d; --green:#34d399; --magenta:#e879f9;
        --paper:#f6f9fc; --ink:#16283c; --text:#e6f1ff; --muted:#8fa9c4;
      }
      .stApp {
        background:
          radial-gradient(1100px 720px at 88% -12%, rgba(34,211,238,.16), transparent 62%),
          radial-gradient(900px 640px at -8% 108%, rgba(59,130,246,.14), transparent 58%),
          radial-gradient(700px 480px at 55% 118%, rgba(20,184,166,.10), transparent 60%),
          linear-gradient(158deg, #050d1a 0%, #0a1626 52%, #081120 100%);
        color: var(--text);
      }
      .stApp::after {
        content:""; position:fixed; inset:0; pointer-events:none; z-index:0; opacity:.05;
        background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.6'/%3E%3C/svg%3E");
      }
      [data-testid="stAppViewContainer"] { position:relative; z-index:1; }
      [data-testid="stHeader"] { background:transparent; }
      [data-testid="stHeader"] button, [data-testid="stToolbar"] button { color:var(--muted); }
      [data-testid="stSidebar"] {
        background:linear-gradient(180deg,#081321 0%,#0a1a2e 100%);
        border-right:1px solid rgba(34,211,238,.28);
      }
      [data-testid="stSidebar"] * { scrollbar-color:#155e75 #081321; }
      [data-testid="stSidebarCollapsedControl"] { color:var(--cyan); }
      .block-container { padding-top:1.4rem; max-width:1500px; }

      h1 { color:var(--text); font-weight:800; letter-spacing:.01em;
           text-shadow:0 0 26px rgba(34,211,238,.35); }
      h1::after { content:""; display:block; height:3px; margin-top:6px; border-radius:3px;
           background:linear-gradient(90deg,var(--cyan),var(--teal) 45%,transparent 90%); }
      h2, h3, h4 { color:#bfefff; }
      .stMarkdown p, .stMarkdown li { color:#d7e6f7; }
      [data-testid="stCaptionContainer"], .stMarkdown small { color:var(--muted); }
      a { color:var(--cyan); }

      .tf-ribbon {
        display:flex; align-items:center; gap:10px; flex-wrap:wrap;
        background:linear-gradient(90deg, rgba(18,40,63,.92), rgba(10,22,38,.85));
        border:1px solid rgba(34,211,238,.35); border-radius:12px;
        padding:9px 16px; margin:2px 0 14px 0;
        color:#bfefff; font-size:.82rem; font-weight:600; letter-spacing:.06em;
        box-shadow:0 6px 22px rgba(2,8,20,.5), inset 0 1px 0 rgba(127,212,232,.14);
      }
      .tf-dot { width:10px; height:10px; border-radius:50%; background:var(--green);
        box-shadow:0 0 0 0 rgba(52,211,153,.7); animation:tf-pulse 1.8s infinite; }
      @keyframes tf-pulse {
        0% { box-shadow:0 0 0 0 rgba(52,211,153,.65); }
        70% { box-shadow:0 0 0 11px rgba(52,211,153,0); }
        100% { box-shadow:0 0 0 0 rgba(52,211,153,0); }
      }

      [data-testid="stMetric"] {
        background:linear-gradient(160deg, rgba(18,40,63,.92), rgba(10,22,38,.92));
        border:1px solid rgba(34,211,238,.30); border-radius:14px; padding:13px 16px;
        box-shadow:0 8px 26px rgba(2,8,20,.5), inset 0 1px 0 rgba(127,212,232,.12);
      }
      [data-testid="stMetricLabel"] { color:#7fd4e8; text-transform:uppercase;
        letter-spacing:.09em; font-size:.7rem; font-weight:700; }
      [data-testid="stMetricValue"] { color:#f2f8ff; font-weight:800; }

      [data-baseweb="tab-list"] {
        gap:6px; background:rgba(10,22,38,.72); border:1px solid rgba(34,211,238,.22);
        border-radius:14px; padding:6px; flex-wrap:wrap;
      }
      [data-baseweb="tab"] { color:var(--muted); background:transparent; border-radius:10px;
        font-weight:600; padding:8px 14px; }
      [data-baseweb="tab"]:hover { color:#bfefff; background:rgba(34,211,238,.10); }
      [data-baseweb="tab"][aria-selected="true"] {
        color:#04222b; background:linear-gradient(90deg,var(--cyan),var(--teal));
        box-shadow:0 0 18px rgba(34,211,238,.35); }
      [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display:none; }

      .stButton > button, .stDownloadButton > button,
      [data-testid="stFormSubmitButton"] > button,
      [data-testid="stBaseButton-secondary"] {
        background:linear-gradient(90deg, rgba(34,211,238,.16), rgba(20,184,166,.16));
        color:#bfefff; border:1px solid rgba(34,211,238,.45); border-radius:10px;
        font-weight:600; transition:all .18s ease;
      }
      .stButton > button:hover, .stDownloadButton > button:hover,
      [data-testid="stFormSubmitButton"] > button:hover,
      [data-testid="stBaseButton-secondary"]:hover {
        border-color:var(--cyan); color:#eafcff;
        box-shadow:0 0 16px rgba(34,211,238,.35); transform:translateY(-1px);
      }
      [data-testid="stBaseButton-primary"],
      .stButton > button[kind="primary"],
      [data-testid="stFormSubmitButton"] > button[kind="primary"] {
        background:linear-gradient(90deg,var(--cyan),var(--teal)); color:#04222b;
        border:none; font-weight:800; box-shadow:0 0 18px rgba(34,211,238,.4);
      }
      [data-testid="stBaseButton-primary"]:hover { filter:brightness(1.08); color:#04222b; }
      button:disabled { opacity:.45; }

      [data-baseweb="input"], [data-baseweb="select"] > div {
        background:#0c1c30 !important; border-color:rgba(34,211,238,.32) !important;
        border-radius:10px !important; color:var(--text) !important;
      }
      .stTextInput input, .stNumberInput input, .stTextArea textarea,
      .stDateInput input, [data-baseweb="input"] input {
        color:var(--text) !important; -webkit-text-fill-color:var(--text) !important;
      }
      [data-baseweb="select"] svg, .stNumberInput button svg { fill:#7fd4e8; }
      .stNumberInput button { color:#7fd4e8; background:transparent; }
      [data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {
        background:#0e1f33; border:1px solid rgba(34,211,238,.3); color:var(--text);
      }
      [role="option"]:hover, [data-baseweb="menu"] li:hover { background:rgba(34,211,238,.14); }
      .stCheckbox label p, .stRadio label p, .stToggle label p { color:#cfe3f5; }
      [data-testid="stFileUploaderDropzone"] {
        background:rgba(12,26,44,.75); border:1.5px dashed rgba(34,211,238,.55);
        border-radius:14px; color:#cfe3f5;
      }
      [data-testid="stFileUploaderDropzone"] small { color:var(--muted); }
      [data-testid="stExpander"] {
        background:rgba(12,26,44,.72); border:1px solid rgba(34,211,238,.24);
        border-radius:12px;
      }
      [data-testid="stExpander"] summary { color:#bfefff; font-weight:600; }
      [data-testid="stExpander"] summary:hover { color:var(--cyan); }

      [data-testid="stAlert"] { border-radius:12px; border:1px solid rgba(34,211,238,.4);
        background:rgba(59,130,246,.12); }
      [data-testid="stAlert"] p, [data-testid="stAlert"] div { color:#dcecff; }
      [data-testid="stAlertContentSuccess"] { background:rgba(52,211,153,.12);
        border-color:rgba(52,211,153,.5); }
      [data-testid="stAlertContentWarning"] { background:rgba(255,176,32,.12);
        border-color:rgba(255,176,32,.55); }
      [data-testid="stAlertContentError"] { background:rgba(255,93,93,.12);
        border-color:rgba(255,93,93,.55); }

      /* Paper cards: documents, tables, charts, code — the manifest motif */
      [data-testid="stDataFrame"], [data-testid="stTable"],
      [data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"],
      [data-testid="stJson"], [data-testid="stCodeBlock"] {
        background:var(--paper); border-radius:14px; padding:10px;
        border:1px solid rgba(127,212,232,.4);
        box-shadow:0 12px 32px rgba(2,8,20,.5);
      }
      [data-testid="stCodeBlock"] pre { background:var(--paper); color:var(--ink); }
      [data-testid="stImage"] img { border-radius:12px;
        box-shadow:0 14px 40px rgba(2,8,20,.55); }
      [data-testid="stGraphvizChart"] svg { filter:drop-shadow(0 8px 22px rgba(2,8,20,.5)); }

      [data-testid="stProgress"] div[role="progressbar"] > div {
        background:linear-gradient(90deg,var(--cyan),var(--teal)); }
      [data-testid="stProgress"] div[role="progressbar"] { background:rgba(18,40,63,.9); }

      .tf-badge { padding:2px 10px; border-radius:12px; color:#081321;
        font-size:.74rem; font-weight:800; letter-spacing:.05em; }
      .tf-banner { background:rgba(255,176,32,.12); border-left:5px solid var(--amber);
        padding:10px 14px; border-radius:8px; font-weight:700; color:#ffd9a0; }
      .tf-stage { border:1px solid rgba(143,169,196,.35); border-radius:12px;
        padding:10px 8px; text-align:center; background:rgba(12,26,44,.7); color:#cfe3f5; }
      .tf-stage.done { border-color:rgba(52,211,153,.7); background:rgba(52,211,153,.12);
        box-shadow:0 0 14px rgba(52,211,153,.18); }
      .tf-stage.run { border-color:rgba(255,176,32,.8); background:rgba(255,176,32,.12);
        box-shadow:0 0 14px rgba(255,176,32,.22); }
      .tf-findcard { border-radius:12px; padding:14px; background:rgba(255,93,93,.10);
        color:#ffe3e3; }

      /* Scrollbars in the artifact's own language */
      * { scrollbar-width:thin; scrollbar-color:#155e75 #081321; }
      *::-webkit-scrollbar { width:10px; height:10px; }
      *::-webkit-scrollbar-track { background:#081321; }
      *::-webkit-scrollbar-thumb { background:linear-gradient(180deg,#155e75,#22d3ee);
        border-radius:8px; border:2px solid #081321; }
      *::-webkit-scrollbar-thumb:hover { background:#22d3ee; }
      *::-webkit-scrollbar-corner { background:#081321; }
    </style>""", unsafe_allow_html=True)


def severity_badge(sev: str) -> str:
    return (f'<span class="tf-badge" style="background:{SEVERITY_COLOR[sev]}">'
            f'{sev.upper()}</span>')


def stage_cards_html(status: dict[str, str]) -> str:
    cells = []
    for a in AGENT_ORDER:
        s = status.get(a, "queued")
        cls = "done" if s == "done" else "run" if s == "running" else ""
        mark = "✅" if s == "done" else "🟡" if s == "running" else "⚪"
        cells.append(f'<div class="tf-stage {cls}" style="flex:1">'
                     f'<div style="font-size:1.3rem">{AGENT_ICON[a]}</div>'
                     f'<div style="font-size:0.8rem;font-weight:700">{a}</div>'
                     f'<div style="font-size:0.75rem">{mark} {s}</div></div>')
    return '<div style="display:flex;gap:8px;flex-wrap:wrap">' + "".join(cells) + "</div>"


def build_cfg_from_widgets() -> RuleConfig:
    cfg = default_rule_config()
    for rid in RULE_META:
        cfg.enabled[rid] = bool(st.session_state.get(f"rule_{rid}", True))
    cfg.qty_tolerance_units = int(st.session_state.get("p_qty", 0))
    cfg.arithmetic_tolerance_pct = float(st.session_state.get("p_arith", 0.5))
    cfg.name_fuzzy_threshold = float(st.session_state.get("p_name", 0.92))
    cfg.goods_overlap_threshold = float(st.session_state.get("p_goods", 0.60))
    cfg.insurance_min_ratio = float(st.session_state.get("p_ins", 1.10))
    return cfg


def bootstrap() -> None:
    seed = int(st.session_state.get("seed_input", 42))
    cfg = build_cfg_from_widgets()
    cases = generate_portfolio(seed)
    results = {c.case_id: process_case(c, cfg) for c in cases}
    for c in cases:
        persist_safe(c, results[c.case_id], seed)
    log_audit("portfolio_generated", f"seed={seed}, cases={len(cases)}, "
              f"findings={sum(len(r.findings) for r in results.values())}")
    st.session_state.update(
        booted=True, seed=seed, cfg=cfg,
        cases={c.case_id: c for c in cases}, order=[c.case_id for c in cases],
        results=results, signoffs={}, attached_hashes=set(),
        gif=build_demo_gif(cases[0], results[cases[0].case_id]),
        autoplay_pending=True)


def reprocess_all() -> None:
    """Live rule application — runs on every rule-widget change."""
    if not st.session_state.get("booted"):
        return
    cfg = build_cfg_from_widgets()
    st.session_state.cfg = cfg
    for cid, case in st.session_state.cases.items():
        res = process_case(case, cfg)
        st.session_state.results[cid] = res
        persist_safe(case, res, st.session_state.seed)
    st.session_state.signoffs = {}
    first = st.session_state.order[0]
    st.session_state.gif = build_demo_gif(st.session_state.cases[first],
                                          st.session_state.results[first])
    log_audit("rules_reapplied", "Rule configuration changed; all cases reprocessed. Reviews reset.")


def run_animation(case: TradeCase, res: CaseResult) -> None:
    """Replay the recorded pipeline event stream with visual pacing."""
    speeds = {"Instant": 0.0, "Fast": 0.15, "Standard": 0.35, "Cinematic": 0.7}
    delay = speeds.get(st.session_state.get("sim_speed", "Standard"), 0.35)
    stage_ph, log_ph = st.empty(), st.empty()
    prog = st.progress(0.0)
    status = {a: "queued" for a in AGENT_ORDER}
    lines: list[str] = []
    steps = res.events
    for i, e in enumerate(steps):
        agent = e["agent"]
        for a in AGENT_ORDER:
            if a == agent:
                status[a] = "running"
            elif AGENT_ORDER.index(a) < AGENT_ORDER.index(agent):
                status[a] = "done"
        stage_ph.markdown(stage_cards_html(status), unsafe_allow_html=True)
        lines.append(f"`{e['ts'][11:19]}` {AGENT_ICON.get(agent, '•')} **{agent}** — {e['msg']}")
        log_ph.markdown("\n\n".join(lines[-8:]))
        prog.progress((i + 1) / len(steps))
        if delay:
            time.sleep(delay)
    stage_ph.markdown(stage_cards_html({a: "done" for a in AGENT_ORDER}), unsafe_allow_html=True)
    prog.empty()


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
def tab_live() -> None:
    first = st.session_state.order[0]
    case, res = st.session_state.cases[first], st.session_state.results[first]
    c1, c2, c3 = st.columns([2, 1.4, 1.6])
    c1.subheader(f"🎬 Live simulation — {case.case_id}")
    c1.caption(f"{case.scenario} · replay of the recorded run (latencies measured during processing)")
    speed = c2.selectbox("Playback speed", ["Instant", "Fast", "Standard", "Cinematic"],
                         index=2, key="sim_speed")
    if c3.button("▶️ Replay live simulation", use_container_width=True):
        st.session_state.autoplay_pending = True
        st.rerun()
    if st.session_state.get("autoplay_pending"):
        run_animation(case, res)
        st.session_state.autoplay_pending = False
    else:
        st.markdown(stage_cards_html({a: "done" for a in AGENT_ORDER}), unsafe_allow_html=True)
        with st.expander("Pipeline event log (recorded)"):
            st.dataframe(pd.DataFrame(res.events), use_container_width=True, hide_index=True)

    st.markdown("#### Cross-document quantity comparison")
    inv, bl, pl = primary(case, "invoice"), primary(case, "bill_of_lading"), primary(case, "packing_list")
    k1, k2, k3, k4 = st.columns(4)
    iq, bq = int(fval(inv, "quantity", 0)), int(fval(bl, "quantity", 0))
    k1.metric(f"Invoice {inv.number}", f"{iq:,} {case.unit}")
    k2.metric(f"B/L {bl.number}", f"{bq:,} {case.unit}", delta=f"{bq - iq:+,} {case.unit}",
              delta_color="normal")
    k3.metric(f"Packing list {pl.number if pl else '—'}", f"{fmt(fval(pl, 'quantity', 0))} {case.unit}")
    k4.metric("L/C value", f"{case.currency} {case.lc_amount:,.2f}")
    if res.findings:
        f0 = res.findings[0]
        st.markdown(
            f'<div class="tf-findcard" style="border:2px solid {SEVERITY_COLOR[f0.severity]}">'
            f'{severity_badge(f0.severity)} &nbsp;<b>{f0.rule_id} — {f0.title}</b> '
            f'(confidence {f0.confidence:.2f} · {f0.ucp})<br>{f0.explanation}<br>'
            + "<br>".join(f"📎 {r}" for r in f0.refs) + "</div>", unsafe_allow_html=True)
    st.markdown(f'<div class="tf-banner">⚠️ {HUMAN_BANNER}</div>', unsafe_allow_html=True)
    st.info(f"**Review Agent recommendation:** {res.recommendation}")

    st.markdown("#### Auto-generated demo recording")
    st.caption("Recorded from this live run as an animated GIF — no screen recorder or encoder needed.")
    g1, g2 = st.columns([2.2, 1])
    g1.image(st.session_state.gif, caption="Live demo: invoice vs B/L quantity mismatch → exception report")
    g2.download_button("⬇️ Download demo video (GIF)", st.session_state.gif,
                       file_name="trade_finance_live_demo.gif", mime="image/gif",
                       use_container_width=True)
    signoff = st.session_state.signoffs.get(case.case_id)
    g2.download_button("⬇️ Exception report (Markdown)", report_md(case, res, signoff),
                       file_name=f"{case.case_id}_report.md", use_container_width=True)
    g2.download_button("⬇️ Exception report (JSON)", report_json(case, res, signoff),
                       file_name=f"{case.case_id}_report.json", use_container_width=True)


def tab_portfolio() -> None:
    st.subheader("📁 Case portfolio")
    rows = []
    for cid in st.session_state.order:
        c, r = st.session_state.cases[cid], st.session_state.results[cid]
        sev = [f.severity for f in r.findings]
        sign = st.session_state.signoffs.get(cid)
        rows.append({"Case": cid, "Scenario": c.scenario, "L/C": c.lc_number,
                     "Amount": f"{c.currency} {c.lc_amount:,.2f}", "Docs": len(c.documents),
                     "Findings": len(r.findings), "Critical": sev.count("critical"),
                     "Status": sign["decision"] if sign else "Awaiting human review",
                     "Recommendation": r.recommendation})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    cid = st.session_state.get("selected_case", st.session_state.order[0])
    c, r = st.session_state.cases[cid], st.session_state.results[cid]
    st.markdown(f"#### Selected: {cid} — {c.scenario}")
    d1, d2 = st.columns(2)
    d1.markdown(f"**Applicant:** {c.applicant}\n\n**Beneficiary:** {c.beneficiary}\n\n"
                f"**Route:** {c.port_loading} → {c.port_discharge} ({c.incoterm})")
    d2.markdown(f"**Latest shipment:** {c.latest_shipment} · **Expiry:** {c.expiry_date}\n\n"
                f"**Presented:** {c.presentation_date} · **Period:** {c.presentation_days} days\n\n"
                f"**Tolerance:** ±{c.tolerance_pct:.1f}% · **Partial shipments:** {fmt(c.partial_allowed)}")
    st.markdown("**Document linkage (Contract Matching Agent)**")
    st.dataframe(pd.DataFrame(r.links), use_container_width=True, hide_index=True)
    if r.findings:
        st.markdown("**Findings**")
        st.dataframe(findings_df(r), use_container_width=True, hide_index=True)
    else:
        st.success("No discrepancies detected for this presentation.")


def tab_documents() -> None:
    st.subheader("🔍 Document explorer — OCR recognition layer")
    cid = st.session_state.get("selected_case", st.session_state.order[0])
    case = st.session_state.cases[cid]
    labels = [f"{DOC_LABELS.get(d.doc_type, d.doc_type)} · {d.number}" for d in case.documents]
    idx = st.selectbox("Document", range(len(labels)), format_func=lambda i: labels[i],
                       key="doc_pick")
    doc = case.documents[idx]
    show_boxes = st.checkbox("Show OCR bounding boxes + confidence", value=True, key="ocr_overlay")
    left, right = st.columns([1.15, 1])
    if doc.image_bytes:
        left.image(overlay_ocr(doc) if show_boxes else doc.image_bytes,
                   caption=f"{doc.number} · engine: {doc.ocr_engine}", use_container_width=True)
    else:
        left.info("No rendered image for this document.")
    right.metric("Classification", DOC_LABELS.get(doc.classified_as, doc.classified_as),
                 delta=f"confidence {doc.class_confidence:.2f}", delta_color="off")
    right.metric("Mean field confidence", f"{doc.mean_confidence():.3f}")
    rows = [{"Field": FIELD_LABELS.get(k, k), "Value": fmt(f.value), "Confidence": f.confidence}
            for k, f in doc.fields.items()]
    right.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True,
                    column_config={"Confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0, format="%.3f")})
    with st.expander("Raw extracted text"):
        st.code(doc.raw_text, language="text")


def tab_review() -> None:
    st.subheader("🧑‍⚖️ Human review & sign-off")
    st.markdown(f'<div class="tf-banner">⚠️ {HUMAN_BANNER}</div>', unsafe_allow_html=True)
    cid = st.session_state.get("selected_case", st.session_state.order[0])
    case, res = st.session_state.cases[cid], st.session_state.results[cid]
    st.markdown(f"**{cid} — {case.scenario}** · {res.recommendation}")
    if not res.findings:
        st.success("Compliant presentation. Proceed to human sign-off below.")
    for f in res.findings:
        with st.expander(f"{SEVERITY_EMOJI[f.severity]} {f.rule_id} — {f.title} "
                         f"[{f.status}] (conf {f.confidence:.2f})"):
            st.markdown(f"{f.explanation}\n\n" + "\n".join(f"- 📎 {r}" for r in f.refs) +
                        f"\n\n*Reference: {f.ucp}*")
            a1, a2 = st.columns([1, 2])
            a1.selectbox("Reviewer action", ["open", "accepted", "waived", "false_positive"],
                         index=["open", "accepted", "waived", "false_positive"].index(f.status),
                         key=f"act_{f.finding_id}",
                         help="accepted = discrepancy confirmed, docs returned; waived = applicant waiver obtained")
            a2.text_input("Reviewer note / justification", value=f.note, key=f"note_{f.finding_id}")
    if res.findings and st.button("💾 Save review decisions", type="primary"):
        for f in res.findings:
            f.status = st.session_state.get(f"act_{f.finding_id}", f.status)
            f.note = st.session_state.get(f"note_{f.finding_id}", f.note)
        persist_safe(case, res, st.session_state.seed)
        log_audit("review_decisions_saved", f"{cid}: " +
                  ", ".join(f"{f.rule_id}={f.status}" for f in res.findings), actor="reviewer")
        st.success("Review decisions saved to the audit trail.")
    st.markdown("---")
    addressed = all(f.status != "open" for f in res.findings)
    with st.form("signoff_form"):
        st.markdown("**Final sign-off** — enabled only when every finding has a reviewer decision.")
        reviewer = st.text_input("Reviewer name", key="reviewer_name")
        decision = st.selectbox("Decision", ["Approve for payment (human decision)",
                                             "Return for correction", "Escalate to senior reviewer"])
        notes = st.text_input("Sign-off notes")
        submitted = st.form_submit_button("✍️ Record human sign-off", disabled=not addressed)
        if submitted:
            if not reviewer.strip():
                st.error("Reviewer name is required.")
            else:
                sign = {"reviewer": reviewer.strip(), "decision": decision,
                        "notes": notes, "ts": now_iso()}
                st.session_state.signoffs[cid] = sign
                try:
                    with closing(db_connect()) as conn:
                        conn.execute("INSERT INTO reviews(case_id, reviewer, decision, notes,"
                                     " created_at) VALUES(?,?,?,?,?)",
                                     (cid, sign["reviewer"], decision, notes, sign["ts"]))
                        conn.commit()
                except sqlite3.Error as e:
                    st.warning(f"Sign-off kept in session; DB write failed: {e}")
                log_audit("human_signoff", f"{cid}: {decision} by {sign['reviewer']}",
                          actor=sign["reviewer"])
                st.success(f"Sign-off recorded: {decision}.")
    if not addressed:
        st.caption("🔒 Sign-off locked: address all open findings first.")
    sign = st.session_state.signoffs.get(cid)
    if sign:
        st.info(f"Signed by **{sign['reviewer']}** at {sign['ts']} — {sign['decision']}")
    r1, r2, r3 = st.columns(3)
    r1.download_button("⬇️ Report (Markdown)", report_md(case, res, sign),
                       file_name=f"{cid}_report.md", use_container_width=True)
    r2.download_button("⬇️ Report (JSON)", report_json(case, res, sign),
                       file_name=f"{cid}_report.json", use_container_width=True)
    r3.download_button("⬇️ Findings (CSV)", findings_df(res).to_csv(index=False),
                       file_name=f"{cid}_findings.csv", use_container_width=True)


def tab_upload() -> None:
    st.subheader("📤 Upload & extract — PDF / image")
    st.caption("Files are processed locally; nothing leaves this machine. Metadata-only persistence "
               "for uploads (image bytes are not stored in the database).")
    if PADDLE_AVAILABLE:
        st.success("PaddleOCR detected — real OCR enabled for image uploads.")
    else:
        st.info("PaddleOCR not installed. Text PDFs are extracted via pypdfium2; image uploads "
                "fall back to manual field entry. Uncomment the optional extras in "
                "requirements.txt to enable PaddleOCR.")
    up = st.file_uploader("Upload a document", type=["pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                          key="uploader")
    if up is None:
        st.markdown("**Try it:** upload any invoice PDF, or attach a manually-entered invoice with "
                    "quantity 1080 to case TF-2026-0038 and watch TF-Q01 fire.")
        return
    data = up.read()
    h = hash(data)
    if h in st.session_state.attached_hashes:
        st.success(f"'{up.name}' already attached this session. See the Review tab for updated findings.")
        return
    img, text, engine = load_upload(data, up.name)
    ocr_conf = 0.0
    if img is not None and not text and PADDLE_AVAILABLE:
        try:
            text, ocr_conf = run_paddle(img)
            engine = f"paddleocr (mean conf {ocr_conf:.2f})"
        except Exception as e:
            st.warning(f"PaddleOCR failed ({e}); falling back to manual entry.")
    c1, c2 = st.columns(2)
    if img is not None:
        c1.image(img, caption=f"Page 1 · {engine}", use_container_width=True)
        if cv2 is not None:
            gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
            th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 31, 10)
            c2.image(th, caption="OpenCV preprocessing (adaptive threshold)", use_container_width=True)
    dtype, dconf = classify_text(text) if text else ("unknown", 0.0)
    extracted = regex_extract(text) if text else {}
    st.markdown(f"**Classification:** {DOC_LABELS.get(dtype, dtype)} (confidence {dconf:.2f}) · "
                f"**Engine:** {engine}")
    if extracted:
        st.json({k: fmt(v) for k, v in extracted.items()})
    cid = st.selectbox("Attach to case", st.session_state.order, key="attach_case",
                       format_func=lambda c: f"{c} — {st.session_state.cases[c].scenario}")
    case = st.session_state.cases[cid]
    cur_list = ["USD", "EUR", "GBP", "CNY", "JPY", "INR", "AED"]
    with st.form("attach_form"):
        st.markdown("**Confirm / complete extracted fields** (human-verified values, confidence 0.99)")
        type_keys = list(DOC_LABELS)
        t = st.selectbox("Document type", type_keys,
                         index=type_keys.index(dtype) if dtype in type_keys else 0,
                         format_func=lambda k: DOC_LABELS[k])
        num = st.text_input("Document number", extracted.get("invoice_number", f"UP-{up.name[:12]}"))
        d = st.date_input("Document date", extracted.get("invoice_date", date(2026, 12, 10)))
        q = st.number_input("Quantity", min_value=0, value=int(extracted.get("quantity", case.quantity)))
        amt = st.number_input("Total amount", min_value=0.0,
                              value=float(extracted.get("total_amount", case.lc_amount)))
        cur_val = extracted.get("currency", case.currency)
        cur = st.selectbox("Currency", cur_list,
                           index=cur_list.index(cur_val) if cur_val in cur_list else 0)
        if st.form_submit_button("📎 Attach document & re-run verification", type="primary"):
            pairs = {"lc_number": case.lc_number,
                     "shipment_ref": f"SHP-2026-{cid.split('-')[-1]}",
                     "currency": cur, "quantity": int(q), "unit": case.unit,
                     "total_amount": float(amt), "unit_price": case.unit_price,
                     "beneficiary": case.beneficiary, "goods": case.goods}
            if t == "invoice":
                pairs.update({"invoice_number": num, "invoice_date": d})
            elif t == "bill_of_lading":
                pairs.update({"bl_number": num, "bl_date": d,
                              "port_loading": case.port_loading, "port_discharge": case.port_discharge,
                              "freight_term": "FREIGHT PREPAID"})
            doc = _mk_doc(cid, t, num, d, pairs)
            doc.source, doc.ocr_engine = "upload", engine
            for f in doc.fields.values():
                f.confidence = 0.99
            if img is not None:
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                doc.image_bytes = buf.getvalue()
            case.documents.append(doc)
            res = process_case(case, st.session_state.cfg)
            st.session_state.results[cid] = res
            persist_safe(case, res, st.session_state.seed)
            log_audit("upload_attached", f"{up.name} → {cid} as {t} ({engine})", actor="user")
            st.session_state.attached_hashes.add(h)
            st.rerun()


def tab_analytics() -> None:
    st.subheader("📊 Analytics & evaluation")
    cases = [st.session_state.cases[c] for c in st.session_state.order]
    results = st.session_state.results
    ev = evaluate_detection(cases, results)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Detection precision", f"{ev['precision']:.3f}")
    m2.metric("Detection recall", f"{ev['recall']:.3f}")
    m3.metric("F1 vs injected truth", f"{ev['f1']:.3f}")
    all_confs = [f.confidence for c in cases for d in c.documents for f in d.fields.values()]
    m4.metric("Mean OCR confidence", f"{np.mean(all_confs):.3f}")
    lat = [sum(r.latency_ms.values()) for r in results.values()]
    m5.metric("Mean pipeline latency", f"{np.mean(lat):.0f} ms")
    st.caption("Ground truth = discrepancies deliberately injected at generation time. "
               "TP/FP/FN computed per case on rule ids.")
    st.dataframe(ev["detail"], use_container_width=True, hide_index=True)

    # v1.2.0: explicit-column RangeIndex frames + Altair (no st.bar_chart
    # index rewriting — fixes KeyError 'index -- streamlit-generated').
    fr = analytics_frames(cases, results)
    ch = analytics_charts(fr)
    n_findings = sum(len(r.findings) for r in results.values())
    c1, c2 = st.columns(2)
    c1.markdown("**Findings by rule**")
    c1.altair_chart(ch["rules"], use_container_width=True)
    c2.markdown("**Findings by severity**")
    c2.altair_chart(ch["severity"], use_container_width=True)
    if n_findings == 0:
        st.caption("No findings under the current rule configuration — rule/severity charts are empty.")
    c3, c4 = st.columns(2)
    c3.markdown("**Measured latency by agent (portfolio total)**")
    c3.altair_chart(ch["latency"], use_container_width=True)
    c4.markdown("**OCR field-confidence distribution**")
    c4.altair_chart(ch["confidence"], use_container_width=True)


def tab_audit() -> None:
    st.subheader("🗄️ Audit history & data governance")
    st.caption(f"Local SQLite database: `{DB_PATH}` · synthetic data by default · uploads stay on "
               "this machine · every generation, rule change, review and sign-off is logged. "
               "Older DB layouts are auto-migrated on connect (legacy tables preserved).")
    table = st.selectbox("Table", ["audit_log", "cases", "documents", "findings", "reviews", "metrics"])
    try:
        df = read_table(table)
    except sqlite3.Error as e:
        st.error(f"Could not read {table}: {e}")
        df = pd.DataFrame()
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(f"⬇️ Export {table} (CSV)", df.to_csv(index=False),
                       file_name=f"{table}.csv")
    st.markdown("---")
    r1, r2 = st.columns(2)
    days = r1.number_input("Retention period (days)", min_value=1, value=90, key="retention_days")
    if r1.button("🧹 Purge audit/metrics older than retention"):
        try:
            n = purge_old(int(days))
            st.success(f"Purged {n} row(s).")
        except sqlite3.Error as e:
            st.error(f"Purge failed: {e}")
    with r2:
        confirm = st.checkbox("I understand this clears all audit tables")
        if st.button("🗑️ Reset database", disabled=not confirm):
            try:
                with closing(db_connect()) as c:
                    for t in EXPECTED_COLUMNS:
                        c.execute(f"DELETE FROM {t}")
                    c.commit()
                log_audit("database_reset", "All tables cleared by user.", actor="user")
                st.success("Database cleared (session results retained).")
            except sqlite3.Error as e:
                st.error(f"Reset failed: {e}")


PG_DDL = """-- PostgreSQL migration schema (production)
CREATE TABLE cases (case_id TEXT PRIMARY KEY, lc_number TEXT, scenario TEXT,
  currency TEXT, lc_amount NUMERIC(18,2), recommendation TEXT, seed INT,
  created_at TIMESTAMPTZ DEFAULT now());
CREATE TABLE documents (doc_id TEXT PRIMARY KEY, case_id TEXT REFERENCES cases(case_id),
  doc_type TEXT, number TEXT, doc_date DATE, ocr_engine TEXT,
  mean_confidence NUMERIC(5,3), source TEXT);
CREATE TABLE findings (finding_id TEXT PRIMARY KEY, case_id TEXT REFERENCES cases(case_id),
  rule_id TEXT, severity TEXT, title TEXT, confidence NUMERIC(5,3),
  status TEXT DEFAULT 'open', note TEXT, created_at TIMESTAMPTZ DEFAULT now());
CREATE TABLE reviews (id BIGSERIAL PRIMARY KEY, case_id TEXT, reviewer TEXT,
  decision TEXT, notes TEXT, created_at TIMESTAMPTZ DEFAULT now());
CREATE TABLE metrics (id BIGSERIAL PRIMARY KEY, ts TIMESTAMPTZ, case_id TEXT,
  agent TEXT, latency_ms NUMERIC(10,2));
CREATE TABLE audit_log (id BIGSERIAL PRIMARY KEY, ts TIMESTAMPTZ DEFAULT now(),
  actor TEXT, action TEXT, detail TEXT);
CREATE INDEX idx_findings_case ON findings(case_id);
CREATE INDEX idx_audit_ts ON audit_log(ts);"""


def tab_docs() -> None:
    st.subheader("📘 Architecture, setup & governance")
    st.graphviz_chart("""
    digraph G { rankdir=LR; bgcolor="transparent";
      graph [fontcolor="#9db4cc"];
      edge [color="#3e5c7a", fontcolor="#7fd4e8"];
      node [shape=box, style="rounded,filled", fillcolor="#eef4fb",
            fontname="Helvetica", fontcolor="#16283c"];
      Upload -> "OCR Agent" -> "Classification Agent" -> "Contract Matching Agent"
             -> "Discrepancy Detection Agent" -> "Review Agent";
      "Review Agent" -> "Human sign-off" [label="mandatory", color="#d64545"];
      "Human sign-off" -> "Verification report";
      "Discrepancy Detection Agent" -> "SQLite audit" [style=dashed];
      "Human sign-off" -> "SQLite audit" [style=dashed];
      "Human sign-off" [fillcolor="#fde8e8"]; }""")
    with st.expander("🪟 Windows 11 quickstart", expanded=True):
        st.code("""# PowerShell (or cmd)
py -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
# or simply: python app.py  (auto-launches Streamlit)
# headless tests: python app.py --selftest

# If PowerShell blocks activation:
Set-ExecutionPolicy -Scope Process RemoteSigned

# Optional real OCR (CPU, heavy): uncomment paddlepaddle + paddleocr
# in requirements.txt, then: pip install -r requirements.txt""", language="powershell")
        st.caption("Python 3.10+ recommended. CPU-only; works offline after installation; no API keys.")
    with st.expander("🔧 Changelog & DB migration"):
        st.markdown(
            "**v1.2.0** — Fixed analytics `KeyError: 'index -- streamlit-generated'` "
            "(MultiIndex `value_counts()` Series passed to `st.bar_chart`). Charts now use "
            "explicit-column RangeIndex frames rendered via Altair; 2 new regression tests "
            "(16 total). Harbor Command Center theme; rules apply live on every widget change; "
            "B/L shortfall delta renders red.\n\n"
            "**v1.1.0** — Fixed `documents` INSERT column-count crash; explicit-column INSERTs "
            "everywhere; automatic non-destructive schema migration (legacy tables preserved — "
            "**no need to delete `trade_finance_audit.db`**); UI-safe persistence.")
    with st.expander("⚖️ Rule catalog (UCP 600-inspired, live-configurable in sidebar)"):
        st.dataframe(pd.DataFrame([{"Rule": k, **v} for k, v in RULE_META.items()]),
                     use_container_width=True, hide_index=True)
        st.caption("Educational/demo rule set — not legal or banking advice.")
    with st.expander("🐘 PostgreSQL migration schema"):
        st.code(PG_DDL, language="sql")
        st.caption("Runtime uses zero-config SQLite; swap db_connect() for psycopg/SQLAlchemy "
                   "in production. FastAPI can wrap process_case() as a service endpoint.")
    with st.expander("📜 License inventory"):
        st.dataframe(pd.DataFrame([
            {"Component": "Streamlit", "License": "Apache-2.0"},
            {"Component": "pandas / numpy", "License": "BSD-3-Clause"},
            {"Component": "Altair / Vega-Lite", "License": "BSD-3-Clause"},
            {"Component": "Pillow", "License": "MIT-CMU (HPND)"},
            {"Component": "OpenCV (headless)", "License": "Apache-2.0"},
            {"Component": "pypdfium2 / PDFium", "License": "BSD-3-Clause / Apache-2.0"},
            {"Component": "PaddleOCR / PaddlePaddle (optional)", "License": "Apache-2.0"},
            {"Component": "SQLite", "License": "Public domain"},
        ]), use_container_width=True, hide_index=True)
    with st.expander("🧪 Self-test suite (16 checks)"):
        if st.button("Run self-tests now"):
            rows = run_selftests()
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)
            failed = sum(1 for r in rows if "FAIL" in r["Result"])
            log_audit("selftests_run", f"{len(rows) - failed}/{len(rows)} passed")
            (st.error if failed else st.success)(
                f"{len(rows) - failed}/{len(rows)} tests passed.")
        st.caption("Also runnable headless: `python app.py --selftest` (CI-friendly exit code).")
    st.markdown("**Governance:** synthetic-first development · deterministic seeds · "
                "human sign-off mandatory before any financial decision · full audit trail · "
                "retention controls · local-only processing.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🚢", layout="wide",
                       initial_sidebar_state="expanded")
    inject_css()
    if not st.session_state.get("booted"):
        bootstrap()
        st.toast("Demo portfolio loaded — live simulation starting", icon="🚢")

    with st.sidebar:
        st.markdown("### 🚢 Trade Finance DI")
        st.caption(f"v{__version__} · synthetic-first · CPU-only · no API keys · human review mandatory")
        st.number_input("Generation seed", min_value=1, value=42, key="seed_input")
        if st.button("🔁 Regenerate portfolio", use_container_width=True):
            st.session_state.booted = False
            st.rerun()
        st.selectbox("Active case", st.session_state.order, key="selected_case",
                     format_func=lambda c: f"{c} — {st.session_state.cases[c].scenario}")
        with st.expander("⚙️ Rule engine — applies live", expanded=True):
            st.caption("Every toggle/parameter re-runs all 8 presentations instantly.")
            for rid, meta in RULE_META.items():
                st.checkbox(f"{rid} · {meta['name']}", value=True, key=f"rule_{rid}",
                            on_change=reprocess_all)
            st.number_input("Quantity tolerance (units)", 0, 100, 0, key="p_qty",
                            on_change=reprocess_all)
            st.number_input("Arithmetic tolerance (%)", 0.0, 5.0, 0.5, 0.1, key="p_arith",
                            on_change=reprocess_all)
            st.number_input("Name similarity threshold", 0.50, 1.00, 0.92, 0.01, key="p_name",
                            on_change=reprocess_all)
            st.number_input("Goods token overlap threshold", 0.0, 1.0, 0.60, 0.05, key="p_goods",
                            on_change=reprocess_all)
            st.number_input("Insurance min ratio (× invoice)", 1.0, 1.5, 1.10, 0.01, key="p_ins",
                            on_change=reprocess_all)
        if st.button("✅ Re-run all cases now", type="primary", use_container_width=True):
            reprocess_all()
            st.rerun()
        st.caption(f"Audit DB: `{DB_PATH.name}` · seed {st.session_state.seed}")

    st.title(f"🚢 {APP_TITLE}")
    st.caption("OCR → Classification → Contract Matching → Discrepancy Detection → Human Review · "
               "UCP 600-inspired rules · explainable exception reports")
    cases = st.session_state.cases
    results = st.session_state.results
    n_docs = sum(len(c.documents) for c in cases.values())
    n_find = sum(len(r.findings) for r in results.values())
    n_crit = sum(1 for r in results.values() for f in r.findings if f.severity == "critical")
    st.markdown(
        f'<div class="tf-ribbon"><span class="tf-dot"></span>'
        f'LIVE COMMAND CENTER &nbsp;·&nbsp; {len(cases)} PRESENTATIONS &nbsp;·&nbsp; '
        f'{n_docs} DOCUMENTS &nbsp;·&nbsp; {n_find} FINDINGS ({n_crit} CRITICAL) &nbsp;·&nbsp; '
        f'SEED {st.session_state.seed} &nbsp;·&nbsp; AUDIT ARMED &nbsp;·&nbsp; HUMAN GATE ENFORCED</div>',
        unsafe_allow_html=True)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Cases", len(cases))
    k2.metric("Documents", n_docs)
    k3.metric("Findings", n_find)
    k4.metric("Critical", n_crit)
    k5.metric("Signed off", len(st.session_state.signoffs))

    tabs = st.tabs(["🎬 Live Simulation", "📁 Portfolio", "🔍 Documents", "🧑‍⚖️ Review",
                    "📤 Upload", "📊 Analytics", "🗄️ Audit", "📘 Docs"])
    with tabs[0]:
        tab_live()
    with tabs[1]:
        tab_portfolio()
    with tabs[2]:
        tab_documents()
    with tabs[3]:
        tab_review()
    with tabs[4]:
        tab_upload()
    with tabs[5]:
        tab_analytics()
    with tabs[6]:
        tab_audit()
    with tabs[7]:
        tab_docs()
    st.caption("⚠️ Demo/educational platform on synthetic data. Not legal, banking or compliance "
               "advice. No automated financial approval — ever.")


def _in_streamlit() -> bool:
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:
        return False


if __name__ == "__main__":
    if _in_streamlit():
        main()
    else:
        parser = argparse.ArgumentParser(description=APP_TITLE)
        parser.add_argument("--selftest", action="store_true", help="run headless test suite")
        args = parser.parse_args()
        if args.selftest:
            rows = run_selftests()
            width = max(len(r["Test"]) for r in rows)
            fails = 0
            for r in rows:
                print(f"{r['Test']:<{width}}  {r['Result']}  ({r['ms']} ms)  {r['Detail']}")
                fails += int("FAIL" in r["Result"])
            print(f"\n{len(rows) - fails}/{len(rows)} tests passed.")
            sys.exit(1 if fails else 0)
        else:
            subprocess.call([sys.executable, "-m", "streamlit", "run",
                             str(Path(__file__).resolve())])