import base64
import html
import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features import audit_single_vehicle, format_term_name

st.set_page_config(
    page_title="AutoAudit · Sri Lanka Vehicle Valuation Suite",
    page_icon=":material/directions_car:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(APP_DIR, "models")
DATA_REPORT_PATH = os.path.join(APP_DIR, "data", "data_quality_report.json")
STATIC_CARS_DIR = os.path.join(APP_DIR, "static", "cars")

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}
PAGE_SIZE = 9

CONDITIONS = ["Used", "Reconditioned", "Brand New"]
FUEL_ORDER = ["Petrol", "Hybrid", "Diesel", "Electric"]

BODY_IMAGE_SLUGS = {
    "Hatchback": "hatchback",
    "SUV / 4x4": "suv",
    "Saloon": "saloon",
    "MPV": "mpv",
    "Station wagon": "wagon",
    "Coupe/Sports": "coupe",
    "Convertible": "convertible",
}

VERDICT_META = {
    "Underpriced Deal": ("deal", "Great Deal · Below Market", "#059669", "Strong Buy — Priced Below Market"),
    "Fair Market Price": ("fair", "Fair Market Price", "#4f46e5", "Fair Quote — Proceed with Inspection"),
    "Moderately High": ("mod", "Slightly Above Market", "#d97706", "Negotiate Toward Fair Value"),
    "Overpriced Alert": ("over", "Overpriced Alert", "#e11d48", "High Markup — Negotiate Firmly"),
}

REPAIR_LABELS = {
    "ev_engine_cc_normalized": "EV engine size set to 0 cc",
    "brand_new_condition_repaired": "Contradictory “Brand New” ads fixed",
    "import_condition_mapped": "“Import” condition mapped by mileage",
    "missing_body_imputed_by_model": "Missing body styles filled from model",
    "mojibake_body_normalized": "Broken text encoding repaired",
}

QUARANTINE_LABELS = {
    "DUPLICATE_VEHICLE_LISTING": "Duplicate reposts removed",
    "EXCLUDED_VANS_INCOMPLETE_SCHEMA": "Vans excluded (missing specs)",
    "OUT_OF_RANGE_YEAR_VINTAGE_OR_PREORDER": "Year out of range (<1980 or >2026)",
    "OUT_OF_MARKET_PRICE_BOUNDS_OR_EXOTIC": "Price outside Rs. 600K–250M",
    "IMPOSSIBLE_ICE_ENGINE_CC": "Invalid engine size",
    "NON_PASSENGER_COMMERCIAL_OR_QUADRICYCLE": "Lorries, buses & tuk-tuks",
    "EXTREME_COHORT_PRICE_TYPO": "Extreme price typos",
    "POST_2022_BELOW_IMPORT_TAX_FLOOR": "Down-payment traps (<Rs. 4.5M)",
    "IMPOSSIBLE_MILEAGE": "Invalid mileage (>500,000 km)",
    "POST_2022_EV_BELOW_TAX_FLOOR": "EV down-payment traps (<Rs. 3.5M)",
}

MODEL_LABELS = {
    "Ridge_Baseline": ("Ridge Regression", "Linear Baseline"),
    "DecisionTree_Baseline": ("Decision Tree", "Tree Baseline"),
    "EBM_Glassbox": ("Explainable Boosting Machine", "Glassbox"),
    "NGBoost_Probabilistic": ("NGBoost (Normal)", "Probabilistic"),
    "EBM_NGBoost_Blend": ("EBM + NGBoost Blend", "Production"),
}

FALLBACK_DEFAULTS = {
    "engine_cc": 1500,
    "year": 2018,
    "mileage_km": 60000,
    "median_price_lkr": 8500000,
    "body": "Hatchback",
    "fuel": "Petrol",
    "transmission": "Automatic",
    "count": 1,
}

PRESETS = {
    "Wagon R · 2018": {
        "brand": "Suzuki",
        "model": "Wagon R",
        "year": 2018,
        "condition": "Used",
        "fuel": "Hybrid",
        "transmission": "Automatic",
        "body": "Hatchback",
        "engine_cc": 660,
        "mileage_km": 68000,
        "location": "Colombo",
        "seller_type": "Verified Dealer",
        "asking_price_lkr": 6_850_000,
    },
    "Aqua · 2015": {
        "brand": "Toyota",
        "model": "Aqua",
        "year": 2015,
        "condition": "Used",
        "fuel": "Hybrid",
        "transmission": "Automatic",
        "body": "Hatchback",
        "engine_cc": 1500,
        "mileage_km": 95000,
        "location": "Colombo",
        "seller_type": "Private Seller",
        "asking_price_lkr": 8_250_000,
    },
    "Raize · 2024": {
        "brand": "Toyota",
        "model": "Raize",
        "year": 2024,
        "condition": "Reconditioned",
        "fuel": "Petrol",
        "transmission": "Automatic",
        "body": "SUV / 4x4",
        "engine_cc": 1000,
        "mileage_km": 12000,
        "location": "Gampaha",
        "seller_type": "Verified Dealer",
        "asking_price_lkr": 13_900_000,
    },
    "BYD ATTO 3 · EV": {
        "brand": "BYD",
        "model": "ATTO 3",
        "year": 2025,
        "condition": "Brand New",
        "fuel": "Electric",
        "transmission": "Automatic",
        "body": "SUV / 4x4",
        "engine_cc": 0,
        "mileage_km": 120,
        "location": "Colombo",
        "seller_type": "Verified Dealer",
        "asking_price_lkr": 16_500_000,
    },
}

FALLBACK_CAR_SVG = (
    '<svg viewBox="0 0 240 110" xmlns="http://www.w3.org/2000/svg">'
    '<ellipse cx="122" cy="97" rx="102" ry="6" fill="#e5e7eb"/>'
    '<path d="M18 80 C18 66 28 60 44 58 L74 38 C82 32 92 30 104 30 L150 30 C164 30 175 34 185 42 '
    'L206 58 C220 60 226 68 226 80 L226 86 L18 86 Z" fill="#cbd5e1"/>'
    '<path d="M86 42 L106 36 L146 36 L170 54 L86 54 Z" fill="#f1f5f9"/>'
    '<circle cx="66" cy="86" r="15" fill="#334155"/><circle cx="66" cy="86" r="6" fill="#e2e8f0"/>'
    '<circle cx="182" cy="86" r="15" fill="#334155"/><circle cx="182" cy="86" r="6" fill="#e2e8f0"/>'
    "</svg>"
)

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
.stApp, .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button, .stApp li,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp td, .stApp th, .stApp a {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
[data-testid="stIconMaterial"] {
  font-family: 'Material Symbols Rounded' !important;
}
.stApp { background: #eef1f8; }
[data-testid="stHeader"],
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stDecoration"],
footer {
  display: none !important;
}
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 1460px;
  padding: 1.1rem 1.4rem 2.2rem 1.4rem !important;
}
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {
  display: none !important;
}

div[class*="st-key-box_leftnav"] {
  background: linear-gradient(180deg, #0b0f2b 0%, #11163d 60%, #0b0f2b 100%) !important;
  border-radius: 22px !important;
  padding: 22px 14px 20px 14px !important;
  border: 1px solid rgba(255, 255, 255, 0.07) !important;
  box-shadow: 0 24px 48px -24px rgba(11, 15, 43, 0.6) !important;
  position: sticky;
  top: 1.1rem;
}
div[class*="st-key-box_leftnav"] [data-testid="stVerticalBlock"] {
  gap: 0.28rem !important;
}
.sb-brand {
  display: flex; align-items: center; gap: 11px;
  padding: 2px 8px 18px 8px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
  margin-bottom: 8px;
}
.sb-icon {
  width: 38px; height: 38px; flex: 0 0 38px; border-radius: 11px;
  background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 8px 18px -6px rgba(99, 102, 241, 0.75);
}
.sb-icon svg { width: 21px; height: 21px; }
.sb-name { font-size: 1.06rem; font-weight: 800; color: #ffffff; letter-spacing: -.02em; line-height: 1.15; }
.sb-sub { font-size: .68rem; color: #94a3b8; font-weight: 500; margin-top: 2px; }
.sb-sec {
  font-size: .64rem; font-weight: 700; letter-spacing: .11em; text-transform: uppercase;
  color: #64748b; padding: 14px 10px 4px 10px;
}
.sb-divider {
  height: 1px; background: rgba(255, 255, 255, 0.07); margin: 10px 8px 2px 8px;
}
div[class*="st-key-box_leftnav"] button[data-testid^="stBaseButton-"] {
  display: flex !important;
  justify-content: flex-start !important;
  align-items: center !important;
  text-align: left !important;
  width: 100% !important;
  border-radius: 11px !important;
  padding: 0.54rem 0.85rem !important;
  min-height: 40px !important;
  transition: background .15s ease, color .15s ease, border-color .15s ease !important;
}
div[class*="st-key-box_leftnav"] button[data-testid^="stBaseButton-"] > div,
div[class*="st-key-box_leftnav"] button[data-testid^="stBaseButton-"] > div > div {
  display: flex !important;
  justify-content: flex-start !important;
  align-items: center !important;
  text-align: left !important;
  width: 100% !important;
  margin: 0 !important;
  gap: 11px !important;
}
div[class*="st-key-box_leftnav"] button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #5b4eff 0%, #4338ca 100%) !important;
  color: #ffffff !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important;
  box-shadow: 0 10px 22px -8px rgba(91, 78, 255, 0.75) !important;
}
div[class*="st-key-box_leftnav"] button[data-testid="stBaseButton-primary"] p {
  color: #ffffff !important; font-weight: 700 !important; font-size: .84rem !important; margin: 0 !important;
}
div[class*="st-key-box_leftnav"] button[data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"] {
  color: #ffffff !important; font-size: 1.12rem !important;
}
div[class*="st-key-box_leftnav"] button[data-testid="stBaseButton-secondary"] {
  background: transparent !important;
  color: #cbd5e1 !important;
  border: 1px solid transparent !important;
  box-shadow: none !important;
}
div[class*="st-key-box_leftnav"] button[data-testid="stBaseButton-secondary"] p {
  color: #cbd5e1 !important; font-weight: 500 !important; font-size: .83rem !important; margin: 0 !important;
}
div[class*="st-key-box_leftnav"] button[data-testid="stBaseButton-secondary"] [data-testid="stIconMaterial"] {
  color: #818cf8 !important; font-size: 1.08rem !important; opacity: 0.9;
}
div[class*="st-key-box_leftnav"] button[data-testid="stBaseButton-secondary"]:hover {
  background: rgba(255, 255, 255, 0.07) !important;
  color: #ffffff !important;
  border-color: rgba(255, 255, 255, 0.09) !important;
}
div[class*="st-key-box_leftnav"] button[data-testid="stBaseButton-secondary"]:hover p,
div[class*="st-key-box_leftnav"] button[data-testid="stBaseButton-secondary"]:hover [data-testid="stIconMaterial"] {
  color: #ffffff !important; opacity: 1;
}
.sb-foot {
  margin-top: 18px;
  padding: 12px 12px;
  border-radius: 14px;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 255, 255, 0.07);
  display: flex; align-items: center; gap: 10px;
}
.sb-foot-ico {
  width: 30px; height: 30px; flex: 0 0 30px; border-radius: 8px;
  background: rgba(99, 102, 241, 0.2); display: flex; align-items: center; justify-content: center;
}
.sb-foot-ico svg { width: 16px; height: 16px; }
.sb-foot-t { font-size: .74rem; font-weight: 700; color: #f1f5f9; line-height: 1.2; }
.sb-foot-s { font-size: .66rem; color: #94a3b8; margin-top: 2px; }

.page-bar {
  display: flex; justify-content: space-between; align-items: center;
  background: #ffffff; border: 1px solid #e4e8f2; border-radius: 18px;
  padding: 13px 20px; margin-bottom: 12px;
  box-shadow: 0 4px 14px -10px rgba(15, 23, 42, 0.06);
}
.pb-title { font-size: 1.18rem; font-weight: 800; color: #0f172a; letter-spacing: -.02em; }
.pb-sub { font-size: .76rem; color: #64748b; margin-top: 1px; }
.pb-right { display: flex; align-items: center; gap: 8px; }
.pb-pill {
  display: inline-flex; align-items: center; gap: 7px;
  font-size: .73rem; font-weight: 600; color: #1e293b;
  background: #f4f6fb; border: 1px solid #e5e8f0; padding: 5px 12px; border-radius: 999px;
}
.pb-pill i {
  width: 7px; height: 7px; border-radius: 50%; background: #10b981;
  box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2);
}
.pb-accent { background: #eef2ff; color: #4338ca; border-color: #c7d2fe; font-weight: 700; }

div[class*="st-key-box_"] {
  background: #ffffff;
  border: 1px solid #e4e8f2;
  border-radius: 20px;
  padding: 16px 18px 14px 18px;
  box-shadow: 0 8px 24px -18px rgba(15, 23, 42, 0.08);
}
div[class*="st-key-box_selector"] {
  padding: 12px 16px 10px 16px !important;
  margin-bottom: 12px;
  border-radius: 18px !important;
}
[data-testid="stWidgetLabel"] p {
  font-size: .66rem !important;
  font-weight: 700 !important;
  letter-spacing: .06em;
  text-transform: uppercase;
  color: #64748b !important;
}
.stCheckbox p, .stCheckbox [data-testid="stWidgetLabel"] p {
  text-transform: none !important;
  letter-spacing: 0 !important;
  font-size: .82rem !important;
  font-weight: 500 !important;
  color: #334155 !important;
}
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="base-input"] {
  background: #f8f9fc !important;
  border-radius: 10px !important;
  border-color: #e2e8f0 !important;
}
[data-testid="stPopover"] > div > button {
  background: #eef2ff !important;
  border: 1px solid #c7d2fe !important;
  color: #4338ca !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  min-height: 38px !important;
}
[data-testid="stPopover"] > div > button p {
  color: #4338ca !important;
  font-weight: 700 !important;
  font-size: .82rem !important;
}
[data-testid="stBaseButton-pills"], [data-testid="stBaseButton-segmented_control"] {
  background: #f8f9fc !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 10px !important;
  color: #334155 !important;
  min-height: 34px;
  padding: 2px 13px !important;
}
[data-testid="stBaseButton-pillsActive"], [data-testid="stBaseButton-segmented_controlActive"] {
  background: #4f46e5 !important;
  border: 1px solid #4f46e5 !important;
  border-radius: 10px !important;
  color: #ffffff !important;
  min-height: 34px;
  padding: 2px 13px !important;
}
[data-testid="stBaseButton-pillsActive"] p, [data-testid="stBaseButton-segmented_controlActive"] p {
  color: #ffffff !important; font-weight: 600 !important;
}

.cw-card {
  background: #ffffff;
  border: 1px solid #e4e8f2;
  border-radius: 22px;
  padding: 22px 24px;
  box-shadow: 0 14px 36px -22px rgba(15, 23, 42, 0.12);
  margin-bottom: 14px;
}
.cw-grid {
  display: grid;
  grid-template-columns: 0.44fr 0.56fr;
  gap: 26px;
  align-items: stretch;
}
.cw-left { display: flex; flex-direction: column; justify-content: space-between; }
.cw-stage {
  position: relative;
  background: radial-gradient(ellipse at 50% 60%, #e8ecff 0%, #f5f7fd 72%);
  border: 1px solid #e6eaff;
  border-radius: 18px;
  height: 210px;
  display: flex; align-items: center; justify-content: center;
  overflow: hidden;
  padding: 14px;
}
.cw-wm {
  position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  font-size: 4rem; font-weight: 900; letter-spacing: -.04em; text-transform: uppercase;
  color: rgba(79, 70, 229, 0.07); pointer-events: none; user-select: none; white-space: nowrap;
}
.cw-stage img {
  position: relative; z-index: 2; max-width: 90%; max-height: 180px; object-fit: contain;
}
.cw-thumbs {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 9px; margin-top: 10px;
}
.cw-thumb {
  background: #f8f9fc; border: 1px solid #eaecf4; border-radius: 13px;
  padding: 7px 6px 6px 6px; text-align: center; text-decoration: none !important;
  transition: all .15s ease; display: block;
}
.cw-thumb:hover { border-color: #4f46e5; background: #eef2ff; transform: translateY(-2px); }
.cw-thumb img { height: 38px; max-width: 90%; object-fit: contain; }
.cw-thumb b { display: block; font-size: .73rem; color: #0f172a; margin-top: 3px; }
.cw-thumb span { display: block; font-size: .63rem; color: #64748b; }

.cw-checks-hdr {
  display: flex; justify-content: space-between; align-items: center;
  font-size: .74rem; font-weight: 700; color: #0f172a; margin: 14px 0 6px 0;
}
.cw-check {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 7.5px 0; border-bottom: 1px solid #f1f3f9; font-size: .78rem;
}
.cw-check:last-child { border-bottom: none; }
.cw-check-l { display: flex; align-items: center; gap: 8px; color: #475569; font-weight: 500; }
.cw-dot {
  width: 20px; height: 20px; border-radius: 6px; background: #eef2ff; color: #4f46e5;
  display: inline-flex; align-items: center; justify-content: center; font-size: .68rem; font-weight: 800;
}
.cw-check-r { font-weight: 700; color: #0f172a; font-size: .78rem; text-align: right; }

.cw-right { display: flex; flex-direction: column; justify-content: space-between; }
.cw-status-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
.vp {
  display: inline-flex; align-items: center; gap: 6px;
  font-size: .72rem; font-weight: 700; padding: 4px 11px; border-radius: 999px; white-space: nowrap;
}
.vp::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
.vp.deal { background: #d1fae5; color: #047857; }
.vp.fair { background: #e0e7ff; color: #4338ca; }
.vp.mod { background: #fef3c7; color: #b45309; }
.vp.over { background: #ffe4e6; color: #be123c; }

.cw-car-title { font-size: 1.48rem; font-weight: 800; color: #0f172a; letter-spacing: -.02em; margin-top: 6px; line-height: 1.18; }
.cw-car-sub { font-size: .78rem; color: #64748b; margin-top: 3px; }

.cw-kpis {
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;
  background: #f8f9fc; border: 1px solid #eceff6; border-radius: 14px;
  padding: 11px 13px; margin: 13px 0 12px 0;
}
.cw-kpis div { border-right: 1px solid #e5e8f0; padding-right: 8px; }
.cw-kpis div:last-child { border-right: none; padding-right: 0; }
.cw-kpis b { display: block; font-size: .98rem; font-weight: 800; color: #0f172a; letter-spacing: -.01em; }
.cw-kpis span { font-size: .66rem; color: #64748b; font-weight: 600; }

.rb-wrap { margin: 4px 0 10px 0; }
.rb-ends { display: flex; justify-content: space-between; font-size: .69rem; color: #64748b; font-weight: 600; }
.rb { position: relative; height: 8px; margin: 18px 4px 24px 4px; }
.rb-track { position: absolute; inset: 0; background: #eef0f6; border-radius: 999px; }
.rb-band { position: absolute; top: 0; bottom: 0; background: linear-gradient(90deg, #818cf8, #4f46e5); border-radius: 999px; }
.rb-mark { position: absolute; top: -5px; width: 3px; height: 18px; border-radius: 3px; background: #0f172a; transform: translateX(-50%); }
.rb-mark span {
  position: absolute; white-space: nowrap; font-size: .68rem; font-weight: 700; color: #0f172a;
  background: #ffffff; border: 1px solid #e5e8f0; padding: 2px 8px; border-radius: 999px;
  box-shadow: 0 3px 8px -3px rgba(15, 23, 42, .2);
}
.rb-mark.fair span { bottom: 21px; }
.rb-mark.ask span { top: 21px; }

.cw-spec-tbl { border-top: 1px solid #eef0f6; }
.cw-spec-row {
  display: flex; justify-content: space-between; align-items: center;
  padding: 8px 2px; border-bottom: 1px solid #f1f3f9; font-size: .8rem;
}
.cw-spec-row span { color: #64748b; font-weight: 500; }
.cw-spec-row b { color: #0f172a; font-weight: 700; font-variant-numeric: tabular-nums; }

.cw-cta-bar {
  display: flex; justify-content: space-between; align-items: center; gap: 14px;
  margin-top: 12px; padding-top: 12px; border-top: 1px solid #eef0f6;
}
.cw-cta-note { font-size: .76rem; color: #475569; line-height: 1.35; }
.cw-cta-note b { display: block; color: #0f172a; font-size: .82rem; margin-bottom: 1px; }
.cw-cta-btn {
  background: linear-gradient(135deg, #5b4eff 0%, #4338ca 100%);
  color: #ffffff; font-weight: 700; font-size: .8rem;
  padding: 10px 18px; border-radius: 11px; white-space: nowrap;
  box-shadow: 0 10px 20px -8px rgba(79, 70, 229, 0.65);
}

.ct { font-size: .95rem; font-weight: 800; color: #0f172a; }
.cs { font-size: .75rem; color: #64748b; margin-top: 2px; margin-bottom: 8px; line-height: 1.4; }
.sec-head { display: flex; justify-content: space-between; align-items: flex-end; margin: 18px 0 10px 0; gap: 12px; }
.sec-title { font-size: 1.15rem; font-weight: 800; color: #0f172a; letter-spacing: -.02em; }
.sec-title span { color: #94a3b8; font-weight: 600; }
.sec-note { font-size: .75rem; color: #64748b; }

.sgrid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 0 0 14px 0; }
.sgrid.two { grid-template-columns: repeat(2, 1fr); margin: 0; }
.scard { background: #ffffff; border: 1px solid #e4e8f2; border-radius: 18px; padding: 14px 16px; }
.scard .k { font-size: .65rem; font-weight: 700; letter-spacing: .07em; text-transform: uppercase; color: #64748b; }
.scard .v { font-size: 1.18rem; font-weight: 800; color: #0f172a; margin-top: 5px; letter-spacing: -.01em; }
.scard .s { font-size: .72rem; color: #64748b; margin-top: 3px; line-height: 1.35; }
.scard.indigo { background: linear-gradient(135deg, #4f46e5 0%, #3730a3 100%); border-color: #4338ca; }
.scard.indigo .k { color: #c7d2fe; }
.scard.indigo .v { color: #ffffff; }
.scard.indigo .s { color: #e0e7ff; }

.lgrid { display: grid; grid-template-columns: repeat(auto-fill, minmax(238px, 1fr)); gap: 14px; }
.lcard {
  position: relative; display: flex; flex-direction: column;
  background: #ffffff; border-radius: 18px; padding: 14px 14px 12px 14px;
  border: 1px solid #e4e8f2; overflow: hidden;
  transition: transform .16s ease, box-shadow .16s ease, border-color .16s ease;
}
.lcard:hover {
  transform: translateY(-3px); border-color: #a5b4fc;
  box-shadow: 0 18px 34px -20px rgba(79, 70, 229, .28);
}
.lcard.hl { background: linear-gradient(155deg, #eef2ff 0%, #ffffff 62%); border-color: #818cf8; }
.lcard.hlr { background: linear-gradient(155deg, #fff1f2 0%, #ffffff 62%); border-color: #fda4af; }
.lc-badge {
  position: absolute; top: 9px; left: 50%; transform: translateX(-50%);
  font-size: .6rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
  color: #ffffff; background: #4f46e5; padding: 2px 9px; border-radius: 999px; z-index: 3;
}
.lc-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; margin-top: 4px; }
.lc-head > div:first-child { min-width: 0; }
.lc-title { font-weight: 700; font-size: .88rem; color: #0f172a; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.lc-sub { font-size: .71rem; color: #64748b; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.lc-price { font-weight: 800; font-size: .85rem; color: #4338ca; background: #eef2ff; padding: 3px 8px; border-radius: 8px; white-space: nowrap; }
.lc-img {
  height: 112px; display: flex; align-items: center; justify-content: center;
  margin: 9px 0 5px 0; background: radial-gradient(ellipse at 50% 60%, #eef2ff 0%, #f8f9fc 72%);
  border-radius: 12px; padding: 6px;
}
.lc-img img { max-width: 92%; max-height: 98px; object-fit: contain; }
.lc-specs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; text-align: center; padding-top: 7px; }
.lc-specs b { display: block; font-size: .76rem; color: #0f172a; font-weight: 700; }
.lc-specs span { font-size: .63rem; color: #64748b; }
.lc-foot { display: flex; justify-content: space-between; align-items: center; margin-top: 10px; gap: 8px; }
.lc-arrow {
  padding: 4px 10px; border-radius: 8px; background: #0f172a;
  color: #ffffff !important; text-decoration: none !important; font-size: .71rem; font-weight: 700; white-space: nowrap;
}
.lc-arrow:hover { background: #4f46e5; }

.tgrid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 14px; }
.tcard { background: #ffffff; border: 1px solid #e4e8f2; border-radius: 18px; padding: 15px 16px; }
.tcard.sel { background: linear-gradient(155deg, #eef2ff 0%, #ffffff 65%); border: 2px solid #4f46e5; box-shadow: 0 14px 28px -18px rgba(79,70,229,.45); }
.tcard .tl { display: flex; justify-content: space-between; align-items: center; }
.tcard .tn { font-size: 1.3rem; font-weight: 800; color: #0f172a; }
.tcard .tv { font-size: 1.08rem; font-weight: 800; color: #4338ca; margin-top: 8px; }
.tcard .tvs { font-size: .7rem; color: #64748b; }
.tcard .row { display: flex; justify-content: space-between; font-size: .75rem; color: #64748b; margin-top: 7px; }
.tcard .row b { color: #0f172a; }

.alert { display: flex; gap: 13px; align-items: flex-start; border-radius: 16px; padding: 13px 16px; margin: 14px 0; font-size: .82rem; line-height: 1.5; border: 1px solid transparent; }
.alert .ai { flex: 0 0 25px; height: 25px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-weight: 800; color: #ffffff; }
.alert .at { font-weight: 700; margin-bottom: 2px; }
.alert.danger { background: #fff1f2; border-color: #fecdd3; color: #881337; }
.alert.danger .ai { background: #e11d48; }
.alert.warn { background: #fffbeb; border-color: #fde68a; color: #78350f; }
.alert.warn .ai { background: #d97706; }
.alert.ok { background: #ecfdf5; border-color: #a7f3d0; color: #064e3b; }
.alert.ok .ai { background: #059669; }

.mini { display: flex; gap: 16px; align-items: center; background: #ffffff; border: 1px solid #e4e8f2; border-radius: 20px; padding: 16px 18px; height: 100%; }
.mini-stage { background: radial-gradient(ellipse at 50% 60%, #e8ecff 0%, #f5f7fd 72%); border-radius: 14px; padding: 10px; width: 165px; flex: 0 0 165px; display: flex; justify-content: center; }
.mini-stage img { max-width: 100%; max-height: 90px; object-fit: contain; }
.mini-title { font-size: 1.2rem; font-weight: 800; color: #0f172a; margin-top: 4px; }
.mini-row { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 8px; font-size: .76rem; color: #64748b; }
.mini-row b { color: #0f172a; }

.tbl { width: 100%; border-collapse: separate; border-spacing: 0; font-size: .8rem; }
.tbl th {
  text-align: right; font-size: .66rem; text-transform: uppercase; letter-spacing: .07em; color: #64748b;
  font-weight: 700; padding: 9px 10px; border-bottom: 1px solid #e6e9f2;
}
.tbl td { text-align: right; padding: 10px; border-bottom: 1px solid #f1f3f9; color: #0f172a; font-variant-numeric: tabular-nums; }
.tbl th:first-child, .tbl td:first-child { text-align: left; }
.tbl tr.best td { background: #eef2ff; font-weight: 700; }
.tbl a { color: #4f46e5 !important; font-weight: 700; text-decoration: none; }
.tag { font-size: .61rem; font-weight: 700; padding: 2px 7px; border-radius: 999px; background: #4f46e5; color: #ffffff; margin-left: 6px; }
.tag.soft { background: #e2e8f0; color: #334155; }
.rlist .ritem { display: flex; justify-content: space-between; gap: 12px; padding: 9px 0; border-bottom: 1px dashed #e2e8f0; font-size: .81rem; color: #334155; }
.rlist .ritem:last-child { border-bottom: none; }
.rlist .ritem b { color: #0f172a; font-weight: 700; }
.empty { text-align: center; padding: 48px 20px; color: #64748b; background: #ffffff; border: 1px solid #e4e8f2; border-radius: 18px; font-size: .86rem; }
.pager { text-align: center; font-size: .8rem; color: #64748b; padding-top: 8px; }
.flabel { font-size: .66rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: #64748b; margin: 8px 0 4px 0; }
@media (max-width: 1100px) {
  .cw-grid { grid-template-columns: 1fr; }
  .cw-kpis, .sgrid, .tgrid { grid-template-columns: repeat(2, 1fr); }
}
</style>
"""


def md(content):
    st.markdown(content, unsafe_allow_html=True)


def esc(text):
    return html.escape(str(text), quote=True).replace("$", "&#36;")


def lkr(value):
    return f"Rs. {float(value):,.0f}"


def lkr_m(value):
    return f"Rs. {float(value) / 1e6:,.2f}M"


def card_title(title, subtitle=""):
    sub = f'<div class="cs">{esc(subtitle)}</div>' if subtitle else ""
    return f'<div class="ct">{esc(title)}</div>{sub}'


@st.cache_data(show_spinner=False)
def load_car_images_b64():
    encoded = {}
    for slug in set(BODY_IMAGE_SLUGS.values()):
        for ext, mime in (("webp", "image/webp"), ("png", "image/png"), ("jpg", "image/jpeg")):
            fpath = os.path.join(STATIC_CARS_DIR, f"{slug}.{ext}")
            if os.path.exists(fpath):
                with open(fpath, "rb") as fh:
                    b64 = base64.b64encode(fh.read()).decode("ascii")
                encoded[slug] = f"data:{mime};base64,{b64}"
                break
    return encoded


def car_img_html(body):
    slug = BODY_IMAGE_SLUGS.get(str(body), "saloon")
    uri = load_car_images_b64().get(slug)
    if uri:
        return f'<img src="{uri}" alt="{esc(body)}">'
    return FALLBACK_CAR_SVG


def style_fig(fig, height, show_legend=False):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=6, r=12, t=8, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, -apple-system, Segoe UI, sans-serif", size=11.5, color="#475569"),
        showlegend=show_legend,
        hoverlabel=dict(bgcolor="#0f172a", bordercolor="#0f172a", font=dict(color="#ffffff", size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5, font=dict(size=11)),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(15,23,42,0.05)", zeroline=False, linecolor="rgba(0,0,0,0)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(15,23,42,0.05)", zeroline=False, linecolor="rgba(0,0,0,0)")
    return fig


@st.cache_resource(show_spinner="Loading vehicle valuation engine…")
def load_models_and_metadata():
    preprocessor = joblib.load(os.path.join(MODELS_DIR, "preprocessor.pkl"))
    ngb_model = joblib.load(os.path.join(MODELS_DIR, "ngboost_auditor.pkl"))
    ebm_model = joblib.load(os.path.join(MODELS_DIR, "ebm_auditor.pkl"))
    with open(os.path.join(MODELS_DIR, "lookup_metadata.json"), "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(os.path.join(MODELS_DIR, "metrics_summary.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return preprocessor, ngb_model, ebm_model, metadata, metrics


@st.cache_data(show_spinner=False)
def load_audit_tables():
    oof_df = pd.read_csv(os.path.join(MODELS_DIR, "market_audit_oof.csv"))
    with open(DATA_REPORT_PATH, "r", encoding="utf-8") as f:
        quality_report = json.load(f)
    return oof_df, quality_report


@st.cache_data(show_spinner=False)
def extract_cached_ebm_global(_ebm_model):
    global_exp = _ebm_model.explain_global()
    overall = global_exp.data()
    term_names = list(overall["names"])
    term_scores = [float(x) for x in overall["scores"]]
    shapes = {}
    for idx, t_name in enumerate(term_names):
        d = global_exp.data(idx)
        if np.asarray(d["scores"]).ndim != 1:
            continue
        names = list(d["names"])
        scores = np.asarray(d["scores"], dtype=float)
        upper = np.asarray(d.get("upper_bounds", scores), dtype=float)
        lower = np.asarray(d.get("lower_bounds", scores), dtype=float)
        if len(names) == len(scores) + 1:
            edges = np.asarray(names, dtype=float)
            x_vals = (0.5 * (edges[:-1] + edges[1:])).tolist()
        else:
            x_vals = [str(n) for n in names]
        shapes[t_name] = {"x": x_vals, "scores": scores.tolist(), "lower": lower.tolist(), "upper": upper.tolist()}
    return term_names, term_scores, shapes


def apply_preset(preset, metadata):
    brand = preset["brand"]
    model = preset["model"]
    if model not in metadata["brand_models_map"].get(brand, []):
        return
    st.session_state["sel_brand"] = brand
    st.session_state[f"sel_model__{brand}"] = model
    st.session_state["active_bm_key"] = f"{brand}__{model}"
    st.session_state["inp_year"] = int(preset["year"])
    st.session_state["inp_cond"] = preset["condition"]
    st.session_state["inp_fuel"] = preset["fuel"]
    st.session_state["inp_trans"] = preset["transmission"]
    st.session_state["inp_body"] = preset["body"]
    st.session_state["inp_cc"] = int(preset["engine_cc"])
    st.session_state["inp_mileage"] = int(preset["mileage_km"])
    st.session_state["inp_loc"] = preset["location"]
    st.session_state["inp_seller"] = preset["seller_type"]
    st.session_state["inp_asking"] = int(preset["asking_price_lkr"])
    st.session_state["nav_page"] = "valuation"


def set_nav_page(page_key):
    st.session_state["nav_page"] = page_key


def seed_model_defaults(bm_key, defaults, metadata):
    st.session_state["active_bm_key"] = bm_key
    st.session_state["inp_fuel"] = defaults["fuel"] if defaults["fuel"] in metadata["fuels"] else metadata["fuels"][0]
    st.session_state["inp_trans"] = (
        defaults["transmission"] if defaults["transmission"] in metadata["transmissions"] else metadata["transmissions"][0]
    )
    st.session_state["inp_body"] = defaults["body"] if defaults["body"] in metadata["bodies"] else metadata["bodies"][0]
    st.session_state["inp_cc"] = (
        0 if str(defaults["fuel"]).lower() == "electric" else int(np.clip(defaults["engine_cc"], 550, 6500))
    )
    st.session_state["inp_year"] = int(np.clip(defaults.get("year", 2018), 1980, 2026))
    st.session_state["inp_mileage"] = int(np.clip(defaults.get("mileage_km", 55000), 0, 500000))
    if st.session_state["inp_year"] >= 2025 and st.session_state["inp_mileage"] <= 500:
        st.session_state["inp_cond"] = "Brand New"
    elif st.session_state["inp_year"] >= 2023:
        st.session_state["inp_cond"] = "Reconditioned"
    else:
        st.session_state["inp_cond"] = "Used"
    st.session_state["inp_asking"] = int(np.clip(defaults.get("median_price_lkr", 8500000), 600000, 250000000))


def ensure_vehicle_state(metadata):
    brands = sorted(metadata["brand_models_map"].keys())
    if st.session_state.get("sel_brand") not in brands:
        st.session_state["sel_brand"] = "Toyota" if "Toyota" in brands else brands[0]
    brand = st.session_state["sel_brand"]
    models = metadata["brand_models_map"][brand]
    m_key = f"sel_model__{brand}"
    if st.session_state.get(m_key) not in models:
        st.session_state[m_key] = "Aqua" if brand == "Toyota" and "Aqua" in models else models[0]
    model = st.session_state[m_key]
    bm_key = f"{brand}__{model}"
    defaults = metadata["model_defaults"].get(bm_key, FALLBACK_DEFAULTS)
    if st.session_state.get("active_bm_key") != bm_key:
        seed_model_defaults(bm_key, defaults, metadata)
    st.session_state.setdefault("inp_loc", "Colombo" if "Colombo" in metadata["locations"] else metadata["locations"][0])
    st.session_state.setdefault("inp_seller", "Verified Dealer")
    return defaults


def current_payload():
    brand = st.session_state["sel_brand"]
    model = st.session_state[f"sel_model__{brand}"]
    fuel = st.session_state.get("inp_fuel", "Hybrid")
    cc = 0.0 if str(fuel).lower() == "electric" else float(st.session_state.get("inp_cc", 1500))
    return {
        "brand": brand,
        "model": model,
        "year": int(st.session_state["inp_year"]),
        "condition": st.session_state["inp_cond"],
        "transmission": st.session_state["inp_trans"],
        "body": st.session_state["inp_body"],
        "fuel": fuel,
        "engine_cc": cc,
        "mileage_km": float(st.session_state["inp_mileage"]),
        "location": st.session_state["inp_loc"],
        "is_member": st.session_state.get("inp_seller") == "Verified Dealer",
        "asking_price_lkr": float(st.session_state["inp_asking"]),
    }


def render_left_rail(metadata):
    st.session_state.setdefault("nav_page", "valuation")
    cur = st.session_state["nav_page"]

    logo_svg = (
        '<svg viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M19 17h2c.6 0 1-.4 1-1v-3c0-.9-.7-1.7-1.5-1.9C18.7 10.6 16 10 16 10s-1.3-1.4-2.2-2.3'
        'c-.5-.4-1.1-.7-1.8-.7H5c-.6 0-1.1.4-1.4.9l-1.4 2.9A3.7 3.7 0 0 0 2 12v4c0 .6.4 1 1 1h2"/>'
        '<circle cx="7" cy="17" r="2"/><path d="M9 17h6"/><circle cx="17" cy="17" r="2"/></svg>'
    )
    shield_svg = (
        '<svg viewBox="0 0 24 24" fill="none" stroke="#a5b4fc" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="m9 12 2 2 4-4"/></svg>'
    )

    with st.container(key="box_leftnav"):
        md(
            '<div class="sb-brand">'
            f'<div class="sb-icon">{logo_svg}</div>'
            '<div><div class="sb-name">AutoAudit</div><div class="sb-sub">Valuation Suite</div></div>'
            "</div>"
        )
        md('<div class="sb-sec">Navigation</div>')
        nav_items = [
            ("valuation", "Price Valuation", ":material/sell:"),
            ("leasing", "Loan & LTV Desk", ":material/account_balance:"),
            ("insights", "Market Insights", ":material/bar_chart:"),
            ("scanner", "Browse Deals", ":material/manage_search:"),
        ]
        for key, label, ico in nav_items:
            st.button(
                label,
                key=f"nav_{key}",
                icon=ico,
                type="primary" if cur == key else "secondary",
                width="stretch",
                on_click=set_nav_page,
                args=(key,),
            )

        md('<div class="sb-divider"></div><div class="sb-sec">Quick Presets</div>')
        for label, pdata in PRESETS.items():
            p_ico = ":material/electric_car:" if pdata["fuel"] == "Electric" else ":material/directions_car:"
            st.button(
                label,
                key=f"pre_{label}",
                icon=p_ico,
                type="secondary",
                width="stretch",
                on_click=apply_preset,
                args=(pdata, metadata),
            )

        md(
            '<div class="sb-foot">'
            f'<div class="sb-foot-ico">{shield_svg}</div>'
            '<div><div class="sb-foot-t">Excise & Market AI</div><div class="sb-foot-s">Post-Import-Lift · SL</div></div>'
            "</div>"
        )


def render_page_bar(title, subtitle):
    md(
        '<div class="page-bar">'
        f'<div><div class="pb-title">{esc(title)}</div><div class="pb-sub">{esc(subtitle)}</div></div>'
        '<div class="pb-right">'
        '<span class="pb-pill"><i></i>Live Valuation Engine</span>'
        '<span class="pb-pill pb-accent">Sri Lanka · Dec 2026</span>'
        "</div></div>"
    )


def listing_card_html(row, variant="", badge=""):
    verdict = str(row["verdict"])
    vcls, vlabel, _, _ = VERDICT_META.get(verdict, ("fair", "Fair Price", "#4f46e5", ""))
    cc_txt = "Electric" if float(row["engine_cc"]) <= 0 else f"{int(row['engine_cc']):,} cc"
    km_txt = f"{float(row['mileage_km']) / 1000:,.0f}k km"
    title = f"{int(row['year'])} {row['brand']} {row['model']}"
    sub = f"{row['condition']} · {row['fuel']} · {row['location']}"
    url = str(row.get("url", ""))
    badge_html = f'<div class="lc-badge">{esc(badge)}</div>' if badge else ""
    arrow_html = (
        f'<a class="lc-arrow" href="{esc(url)}" target="_blank" rel="noopener">View Ad ↗</a>'
        if url.startswith("http")
        else ""
    )
    card_cls = f"lcard {variant}".strip()
    short_v = vlabel.split("·")[0].strip()
    return (
        f'<div class="{card_cls}">{badge_html}'
        f'<div class="lc-head"><div><div class="lc-title" title="{esc(row.get("title", title))}">{esc(title)}</div>'
        f'<div class="lc-sub">{esc(sub)}</div></div><div class="lc-price">{lkr_m(row["price_lkr"])}</div></div>'
        f'<div class="lc-img">{car_img_html(row.get("body", ""))}</div>'
        f'<div class="lc-specs"><div><b>{cc_txt}</b><span>Engine</span></div>'
        f'<div><b>{km_txt}</b><span>Mileage</span></div>'
        f'<div><b>{lkr_m(row["fair_value_lkr"])}</b><span>Fair value</span></div></div>'
        f'<div class="lc-foot"><span class="vp {vcls}">{esc(short_v)} ({float(row["pct_vs_fair"]):+.1f}%)</span>{arrow_html}</div>'
        "</div>"
    )


def monthly_lease_estimate(price_lkr, ltv=0.70, annual_rate=0.145, months=60):
    principal = float(price_lkr) * ltv
    r = annual_rate / 12.0
    return principal * (r * (1 + r) ** months) / ((1 + r) ** months - 1)


def edge_label_style(p):
    if p < 14:
        return "left:0;transform:none;"
    if p > 86:
        return "left:auto;right:0;transform:none;"
    return "left:50%;transform:translateX(-50%);"


def build_showcase_card_html(res, defaults, nearby_comps):
    inp = res["input"]
    verdict = res["verdict"]
    vcls, vlabel, vcolor, cta_text = VERDICT_META[verdict]

    fair = res["fair_value_lkr"]
    ask = res["asking_price_lkr"]
    lo = res["band_low_80_lkr"]
    hi = res["band_high_80_lkr"]
    diff = res["variance_lkr"]
    pct = res["variance_pct"]

    cc_disp = "Electric (0 cc)" if inp["engine_cc"] <= 0 else f"{int(inp['engine_cc']):,} cc"
    title = f"{inp['year']} {inp['brand']} {inp['model']}"
    sub = f"{inp['condition']} · {inp['fuel']} · {cc_disp} · {inp['transmission']} · {inp['body']} · {inp['location']}"

    thumbs = []
    for _, crow in nearby_comps.head(3).iterrows():
        c_url = str(crow.get("url", ""))
        tag_open = f'<a class="cw-thumb" href="{esc(c_url)}" target="_blank" rel="noopener">' if c_url.startswith("http") else '<div class="cw-thumb">'
        tag_close = "</a>" if c_url.startswith("http") else "</div>"
        thumbs.append(
            f"{tag_open}{car_img_html(crow.get('body', inp['body']))}"
            f"<b>{lkr_m(crow['price_lkr'])}</b>"
            f"<span>{int(crow['year'])} · {float(crow['mileage_km'])/1000:,.0f}k km</span>{tag_close}"
        )
    thumbs_html = f'<div class="cw-thumbs">{"".join(thumbs)}</div>' if thumbs else ""

    wear = res["wear_sanity"]
    comp_cnt = int(defaults.get("count", 0))
    liq_txt = f"High ({comp_cnt} ads)" if comp_cnt >= 40 else (f"Moderate ({comp_cnt} ads)" if comp_cnt >= 10 else f"Limited ({comp_cnt} ads)")
    seller_txt = "Verified Dealer" if inp["is_member"] else "Private Individual"

    check_svg = (
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>'
    )
    checks_html = (
        '<div class="cw-checks-hdr"><span>Vehicle Audit Checks</span><span>Status</span></div>'
        f'<div class="cw-check"><span class="cw-check-l"><span class="cw-dot">{check_svg}</span>Odometer ({wear["km_per_year"]:,.0f} km/yr)</span>'
        f'<span class="cw-check-r">{esc(wear["status"])}</span></div>'
        f'<div class="cw-check"><span class="cw-check-l"><span class="cw-dot">{check_svg}</span>Excise Duty Bracket</span>'
        f'<span class="cw-check-r">{esc(res["excise_cc_bracket"])} · {lkr_m(res["est_excise_floor_lkr"])}</span></div>'
        f'<div class="cw-check"><span class="cw-check-l"><span class="cw-dot">{check_svg}</span>Market Supply</span>'
        f'<span class="cw-check-r">{esc(liq_txt)}</span></div>'
        f'<div class="cw-check"><span class="cw-check-l"><span class="cw-dot">{check_svg}</span>Seller Channel</span>'
        f'<span class="cw-check-r">{esc(seller_txt)}</span></div>'
    )

    s_lo = min(lo, ask) * 0.93
    s_hi = max(hi, ask) * 1.07

    def pos(v):
        return float(np.clip((v - s_lo) / (s_hi - s_lo) * 100.0, 0.0, 100.0))

    p_lo, p_hi, p_f, p_a = pos(lo), pos(hi), pos(fair), pos(ask)
    bar_html = (
        '<div class="rb-wrap">'
        f'<div class="rb-ends"><span>Low market · {lkr_m(lo)}</span><span>High market · {lkr_m(hi)}</span></div>'
        '<div class="rb"><div class="rb-track"></div>'
        f'<div class="rb-band" style="left:{p_lo:.2f}%;width:{max(p_hi - p_lo, 0.5):.2f}%"></div>'
        f'<div class="rb-mark fair" style="left:{p_f:.2f}%"><span style="{edge_label_style(p_f)}">Fair · {lkr_m(fair)}</span></div>'
        f'<div class="rb-mark ask" style="left:{p_a:.2f}%;background:{vcolor}">'
        f'<span style="{edge_label_style(p_a)}color:{vcolor}">Quote · {lkr_m(ask)}</span></div>'
        "</div></div>"
    )

    opening_bid = min(fair * 0.94, ask * 0.97)
    walk_away = fair * 1.05
    est_pmt = monthly_lease_estimate(min(ask, fair))
    diff_sign = "+" if diff >= 0 else "−"
    diff_txt = f"{diff_sign}Rs. {abs(diff):,.0f} ({pct:+.1f}%)"

    spec_rows = [
        ("Estimated Fair Market Price", lkr(fair)),
        ("Seller Asking Price", lkr(ask)),
        ("Difference vs. Fair Value", diff_txt),
        ("Suggested Opening Offer", lkr(opening_bid)),
        ("Walk-Away Maximum Price", lkr(walk_away)),
        ("Est. Monthly Lease (5 yr · 70% LTV)", f"Rs. {est_pmt:,.0f} / mo"),
    ]
    specs_html = "".join(
        f'<div class="cw-spec-row"><span>{esc(k)}</span><b>{esc(v)}</b></div>' for k, v in spec_rows
    )

    return (
        '<div class="cw-card"><div class="cw-grid">'
        '<div class="cw-left">'
        f'<div><div class="cw-stage"><div class="cw-wm">{esc(inp["model"])}</div>{car_img_html(inp["body"])}</div>'
        f"{thumbs_html}</div>"
        f"<div>{checks_html}</div>"
        "</div>"
        '<div class="cw-right"><div>'
        f'<div class="cw-status-row"><span class="vp {vcls}">{esc(vlabel)}</span></div>'
        f'<div class="cw-car-title">{esc(title)}</div>'
        f'<div class="cw-car-sub">{esc(sub)}</div>'
        '<div class="cw-kpis">'
        f'<div><b>{lkr_m(fair)}</b><span>Est. Fair Price</span></div>'
        f'<div><b>{lo/1e6:,.2f}–{hi/1e6:,.2f}M</b><span>Normal Market Range</span></div>'
        f'<div><b>{lkr_m(ask)}</b><span>Seller Quote</span></div>'
        f'<div><b>{pct:+.1f}%</b><span>vs. Market</span></div>'
        "</div>"
        f"{bar_html}"
        f'<div class="cw-spec-tbl">{specs_html}</div>'
        "</div>"
        '<div class="cw-cta-bar">'
        f'<div class="cw-cta-note"><b>Buyer Guidance</b>Safe bank collateral floor: {lkr(res["leasing_floor_15_lkr"])}</div>'
        f'<div class="cw-cta-btn">{esc(cta_text)}</div>'
        "</div></div></div></div>"
    )


def build_local_waterfall_chart(ebm_local, top_k=7):
    terms = ebm_local["terms"]
    shown = terms[:top_k]
    rest = terms[top_k:]
    rest_lkr = sum(t["lkr_impact"] for t in rest)

    labels = ["Sri Lanka market baseline"]
    measures = ["absolute"]
    values = [ebm_local["base_lkr"]]
    texts = [lkr_m(ebm_local["base_lkr"])]
    hovers = [f"Market average baseline: {lkr(ebm_local['base_lkr'])}"]
    for t in shown:
        value_txt = str(t["value"]).replace("__", " ")
        if value_txt.endswith(".00"):
            value_txt = value_txt[:-3]
        labels.append(f"{t['label']} · {value_txt}")
        measures.append("relative")
        values.append(t["lkr_impact"])
        sign = "+" if t["lkr_impact"] >= 0 else "−"
        texts.append(f"{sign}{abs(t['lkr_impact']) / 1e6:,.2f}M")
        hovers.append(f"{t['label']}: {value_txt}<br>Effect: {lkr(t['lkr_impact'])} ({t['pct_effect']:+.1f}%)")
    if rest:
        labels.append(f"Other {len(rest)} minor specs")
        measures.append("relative")
        values.append(rest_lkr)
        sign = "+" if rest_lkr >= 0 else "−"
        texts.append(f"{sign}{abs(rest_lkr) / 1e6:,.2f}M")
        hovers.append(f"Remaining specs combined: {lkr(rest_lkr)}")
    labels.append("Estimated fair value")
    measures = measures + ["total"]
    values = values + [0.0]
    texts = texts + [lkr_m(ebm_local["ebm_pred_lkr"])]
    hovers = hovers + [f"Explainable model estimate: {lkr(ebm_local['ebm_pred_lkr'])}"]

    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measures,
            y=labels,
            x=values,
            text=texts,
            textposition="outside",
            textfont=dict(size=11, color="#334155"),
            hovertext=hovers,
            hoverinfo="text",
            connector=dict(line=dict(color="rgba(148,163,184,0.4)", width=1)),
            increasing=dict(marker=dict(color="#10b981")),
            decreasing=dict(marker=dict(color="#f43f5e")),
            totals=dict(marker=dict(color="#4f46e5")),
        )
    )
    style_fig(fig, 350)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=11, color="#334155"))
    fig.update_xaxes(tickprefix="Rs. ", tickformat="~s")
    return fig


def render_page_valuation(preprocessor, ngb_model, ebm_model, metadata, oof_df):
    render_page_bar(
        "Vehicle Valuation & Audit Details",
        "Pick a car, enter the asking price, and review the instant market valuation & negotiation guide",
    )

    brands = sorted(metadata["brand_models_map"].keys())
    fuel_options = [f for f in FUEL_ORDER if f in metadata["fuels"]] + [
        f for f in metadata["fuels"] if f not in FUEL_ORDER
    ]

    with st.container(key="box_selector"):
        c1, c2, c3, c4, c5, c6 = st.columns([1.1, 1.1, 0.72, 0.9, 1.15, 0.88], gap="small")
        with c1:
            brand = st.selectbox("Brand", brands, key="sel_brand")
        models = metadata["brand_models_map"][brand]
        m_key = f"sel_model__{brand}"
        if st.session_state.get(m_key) not in models:
            st.session_state[m_key] = "Aqua" if brand == "Toyota" and "Aqua" in models else models[0]
        with c2:
            model = st.selectbox("Model", models, key=m_key)

        bm_key = f"{brand}__{model}"
        defaults = metadata["model_defaults"].get(bm_key, FALLBACK_DEFAULTS)
        if st.session_state.get("active_bm_key") != bm_key:
            seed_model_defaults(bm_key, defaults, metadata)

        with c3:
            st.number_input("Year", min_value=1980, max_value=2026, step=1, key="inp_year")
        with c4:
            st.number_input("Mileage (km)", min_value=0, max_value=500000, step=1000, key="inp_mileage")
        with c5:
            st.number_input(
                "Asking Price (LKR)",
                min_value=500000,
                max_value=300000000,
                step=50000,
                key="inp_asking",
            )
        with c6:
            st.markdown('<div style="height:21px"></div>', unsafe_allow_html=True)
            with st.popover("More Specs", icon=":material/tune:", width="stretch"):
                if st.session_state.get("inp_cond") not in CONDITIONS:
                    st.session_state["inp_cond"] = "Used"
                st.selectbox("Condition", CONDITIONS, key="inp_cond")
                if st.session_state.get("inp_fuel") not in fuel_options:
                    st.session_state["inp_fuel"] = fuel_options[0]
                fuel = st.selectbox("Fuel Type", fuel_options, key="inp_fuel")
                is_ev = str(fuel).lower() == "electric"
                if is_ev:
                    st.session_state["inp_cc"] = 0
                elif int(st.session_state.get("inp_cc", 1500) or 0) < 550:
                    st.session_state["inp_cc"] = int(np.clip(defaults.get("engine_cc", 1500) or 1500, 550, 6500))
                st.number_input(
                    "Engine Capacity (cc)",
                    min_value=0 if is_ev else 550,
                    max_value=0 if is_ev else 6500,
                    step=50,
                    disabled=is_ev,
                    key="inp_cc",
                )
                st.selectbox("Body Style", metadata["bodies"], key="inp_body")
                st.selectbox("Transmission", metadata["transmissions"], key="inp_trans")
                st.selectbox("District", metadata["locations"], key="inp_loc")
                if st.session_state.get("inp_seller") not in ["Verified Dealer", "Private Seller"]:
                    st.session_state["inp_seller"] = "Verified Dealer"
                st.selectbox("Seller Type", ["Verified Dealer", "Private Seller"], key="inp_seller")

    payload = current_payload()
    res = audit_single_vehicle(
        payload,
        preprocessor=preprocessor,
        ngb_model=ngb_model,
        ebm_model=ebm_model,
        metadata=metadata,
    )
    st.session_state["latest_audit_result"] = res

    comps = oof_df[(oof_df["brand"] == payload["brand"]) & (oof_df["model"] == payload["model"])].copy()
    nearby = comps[comps["year"].between(payload["year"] - 3, payload["year"] + 3)].copy()
    if len(nearby) < 3:
        nearby = comps.copy()
    nearby["year_gap"] = (nearby["year"] - payload["year"]).abs()
    nearby["km_gap"] = (nearby["mileage_km"] - payload["mileage_km"]).abs()
    nearby = nearby.sort_values(["year_gap", "km_gap"]).head(6)

    md(build_showcase_card_html(res, defaults, nearby))

    b_left, b_right = st.columns([0.48, 0.52], gap="medium")
    with b_left:
        with st.container(key="box_waterfall"):
            md(
                card_title(
                    "What drives this vehicle's price?",
                    "How each attribute adds to or subtracts from the Sri Lankan market average",
                )
            )
            st.plotly_chart(
                build_local_waterfall_chart(res["ebm_local"]),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="ch_waterfall",
            )
    with b_right:
        with st.container(key="box_comps_tbl"):
            md(
                card_title(
                    f"Comparable {payload['brand']} {payload['model']} listings ({len(nearby)})",
                    "Real verified advertisements currently on ikman.lk",
                )
            )
            if nearby.empty:
                md('<div class="empty">No comparable live listings found for this exact model.</div>')
            else:
                rows_html = []
                for _, crow in nearby.iterrows():
                    vcls, vlbl, _, _ = VERDICT_META.get(str(crow["verdict"]), ("fair", "Fair", "#4f46e5", ""))
                    short_lbl = vlbl.split("·")[0].strip()
                    rows_html.append(
                        f"<tr><td><b>{int(crow['year'])}</b> · {esc(crow['condition'])} · {float(crow['mileage_km'])/1000:,.0f}k km<br>"
                        f"<span style=\"font-size:.7rem;color:#64748b\">{esc(crow['location'])} · {esc(crow['fuel'])}</span></td>"
                        f"<td><b>{lkr_m(crow['price_lkr'])}</b></td>"
                        f"<td>{lkr_m(crow['fair_value_lkr'])}</td>"
                        f"<td><span class=\"vp {vcls}\">{esc(short_lbl)}</span></td>"
                        f"<td><a href=\"{esc(crow['url'])}\" target=\"_blank\" rel=\"noopener\">Open ↗</a></td></tr>"
                    )
                md(
                    '<table class="tbl"><thead><tr><th>Specs & District</th><th>Asking</th><th>Fair</th><th>Status</th><th>Link</th></tr></thead>'
                    f"<tbody>{''.join(rows_html)}</tbody></table>"
                )


def render_page_leasing(preprocessor, ngb_model, ebm_model, metadata, metrics):
    render_page_bar(
        "Loan & Collateral LTV Desk",
        "Calculate safe leasing limits anchored to conservative resale floors rather than inflated seller quotes",
    )

    res = st.session_state.get("latest_audit_result")
    if res is None:
        ensure_vehicle_state(metadata)
        res = audit_single_vehicle(
            current_payload(),
            preprocessor=preprocessor,
            ngb_model=ngb_model,
            ebm_model=ebm_model,
            metadata=metadata,
        )
        st.session_state["latest_audit_result"] = res

    inp = res["input"]
    asking = res["asking_price_lkr"]
    fair = res["fair_value_lkr"]
    band_high = res["band_high_80_lkr"]
    base_floor = res["leasing_floor_15_lkr"]
    title = f"{inp['year']} {inp['brand']} {inp['model']}"
    sub = f"{inp['condition']} · {inp['fuel']} · {inp['location']}"

    st.session_state.setdefault("lease_ltv", 70)
    top_l, top_r = st.columns([0.45, 0.55], gap="medium")
    with top_l:
        md(
            f'<div class="mini"><div class="mini-stage">{car_img_html(inp["body"])}</div><div>'
            '<div class="flabel" style="margin:0">Active Collateral Vehicle</div>'
            f'<div class="mini-title">{esc(title)}</div><div class="lc-sub">{esc(sub)}</div>'
            f'<div class="mini-row"><span>Quote <b>{lkr_m(asking)}</b></span><span>Fair <b>{lkr_m(fair)}</b></span>'
            f'<span>Floor <b>{lkr_m(base_floor)}</b></span></div></div></div>'
        )
    with top_r:
        with st.container(key="box_controls"):
            md(
                card_title(
                    "Underwriting & tax-shift stress test",
                    "Simulate import tax revisions and select a Loan-to-Value (LTV) tier",
                )
            )
            tax_shift = st.slider(
                "Market resale shift from import duty changes (%)",
                min_value=-15.0,
                max_value=10.0,
                value=0.0,
                step=0.5,
                key="lease_shift",
            )
            ltv = st.pills("LTV policy tier", [50, 60, 70, 80], key="lease_ltv", format_func=lambda v: f"{v}% LTV") or 70

    shift = 1.0 + tax_shift / 100.0
    s_fair = fair * shift
    s_floor = base_floor * shift
    s_ceiling = band_high * shift
    safe_loan = s_floor * ltv / 100.0
    naive_loan = asking * ltv / 100.0
    exposure = max(0.0, naive_loan - safe_loan)

    tiers = []
    for t in [50, 60, 70, 80]:
        t_safe = s_floor * t / 100.0
        t_naive = asking * t / 100.0
        down = max(0.0, asking - t_safe)
        cushion = (1.0 - t_safe / max(s_fair, 1.0)) * 100.0
        if t_naive > s_floor:
            risk = '<span class="vp over">High Risk</span>'
        elif t >= 70:
            risk = '<span class="vp mod">Moderate</span>'
        else:
            risk = '<span class="vp deal">Safe</span>'
        sel = " sel" if t == ltv else ""
        tiers.append(
            f'<div class="tcard{sel}"><div class="tl"><div class="tn">{t}%</div>{risk}</div>'
            f'<div class="tv">{lkr_m(t_safe)}</div><div class="tvs">Max safe loan disbursement</div>'
            f'<div class="row"><span>Buyer down payment</span><b>{lkr_m(down)}</b></div>'
            f'<div class="row"><span>Loan on asking quote</span><b>{lkr_m(t_naive)}</b></div>'
            f'<div class="row"><span>Equity buffer</span><b>{cushion:.1f}%</b></div></div>'
        )
    md(f'<div class="tgrid">{"".join(tiers)}</div>')

    if asking > band_high:
        md(
            '<div class="alert danger"><div class="ai">!</div><div>'
            '<div class="at">Over-financing alert: Quote exceeds fair-market ceiling</div>'
            f"Seller quote ({lkr(asking)}) sits <b>{lkr(asking - band_high)}</b> above the fair-market ceiling ({lkr(band_high)}). "
            f"Advancing {ltv}% of invoice creates <b>{lkr(exposure)}</b> in uncollateralised exposure. Cap loan at <b>{lkr(safe_loan)}</b>.</div></div>"
        )
    elif naive_loan > s_floor:
        md(
            '<div class="alert warn"><div class="ai">!</div><div>'
            '<div class="at">Caution: Tight collateral buffer</div>'
            f"Under a {tax_shift:+.1f}% market shift, lending {ltv}% of the asking price ({lkr(naive_loan)}) exceeds the conservative "
            f"liquidation floor ({lkr(s_floor)}) by <b>{lkr(naive_loan - s_floor)}</b>.</div></div>"
        )
    else:
        md(
            '<div class="alert ok"><div class="ai">✓</div><div>'
            '<div class="at">Collateral adequacy pass</div>'
            f"The seller quote is within fair-market bounds and a {ltv}% facility ({lkr(safe_loan)}) stays safely below the "
            f"liquidation floor ({lkr(s_floor)}).</div></div>"
        )

    c1, c2 = st.columns([0.4, 0.6], gap="medium")
    with c1:
        breach = metrics["ngboost_calibration"]["blend_leasing_15th_pct_floor_empirical_breach"]
        cards = [
            ("indigo", "Max safe loan", lkr(safe_loan), f"{ltv}% of stressed resale floor"),
            ("", "Required down payment", lkr(max(0.0, asking - safe_loan)), f"Based on {lkr_m(asking)} quote"),
            ("", "Over-financing exposure", lkr(exposure), f"Naive {ltv}% of quote = {lkr_m(naive_loan)}"),
            ("", "Conservative resale floor", lkr(s_floor), f"85% confidence floor (OOF breach {breach:.1f}%)"),
        ]
        body = "".join(
            f'<div class="scard {cls}"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div><div class="s">{esc(s)}</div></div>'
            for cls, k, v, s in cards
        )
        md(f'<div class="sgrid two">{body}</div>')
    with c2:
        with st.container(key="box_ladder"):
            md(card_title("Collateral & loan exposure ladder", "Comparison in LKR millions under current scenario"))
            labels = [
                f"Safe {ltv}% loan",
                f"Loan on quote ({ltv}%)",
                "Conservative floor",
                "Fair market value",
                "Market ceiling",
                "Seller asking quote",
            ]
            vals = [safe_loan, naive_loan, s_floor, s_fair, s_ceiling, asking]
            colors = ["#10b981", "#f59e0b", "#94a3b8", "#4f46e5", "#64748b", "#e11d48" if asking > band_high else "#0f172a"]
            fig = go.Figure(
                go.Bar(
                    y=labels,
                    x=[v / 1e6 for v in vals],
                    orientation="h",
                    marker=dict(color=colors, cornerradius=6),
                    text=[f"{v / 1e6:,.2f}M" for v in vals],
                    textposition="outside",
                    textfont=dict(size=11, color="#334155"),
                    hovertemplate="%{y}: Rs. %{x:.2f}M<extra></extra>",
                )
            )
            style_fig(fig, 280)
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(range=[0, max(vals) / 1e6 * 1.18], ticksuffix="M")
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key="ch_ladder")


def plot_curve(shape, x_label, x_min=None, x_max=None, scale_x=1.0, vlines=None):
    x = np.asarray(shape["x"], dtype=float) * scale_x
    scores = (np.exp(np.asarray(shape["scores"], dtype=float)) - 1.0) * 100.0
    lower = (np.exp(np.asarray(shape["lower"], dtype=float)) - 1.0) * 100.0
    upper = (np.exp(np.asarray(shape["upper"], dtype=float)) - 1.0) * 100.0
    mask = np.ones_like(x, dtype=bool)
    if x_min is not None:
        mask &= x >= x_min
    if x_max is not None:
        mask &= x <= x_max
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x[mask], x[mask][::-1]]),
            y=np.concatenate([upper[mask], lower[mask][::-1]]),
            fill="toself",
            fillcolor="rgba(79,70,229,0.14)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x[mask],
            y=scores[mask],
            mode="lines",
            line=dict(color="#4f46e5", width=2.6, shape="spline", smoothing=0.4),
            hovertemplate=f"{x_label}: %{{x:,.0f}}<br>Price effect: %{{y:+.1f}}%<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(100,116,139,0.45)")
    for vx, vlabel in vlines or []:
        fig.add_vline(
            x=vx,
            line_dash="dot",
            line_color="#e11d48",
            line_width=1.2,
            annotation_text=vlabel,
            annotation_position="top",
            annotation_font=dict(size=10, color="#e11d48"),
        )
    style_fig(fig, 245)
    fig.update_yaxes(ticksuffix="%")
    fig.update_xaxes(title=dict(text=x_label, font=dict(size=11, color="#64748b")))
    return fig


def render_page_insights(ebm_model, metrics):
    render_page_bar(
        "2026 Sri Lanka Market Insights",
        "Depreciation curves, excise duty cliffs, and 5-fold cross-validation model accuracy",
    )

    term_names, term_scores, shapes = extract_cached_ebm_global(ebm_model)
    models = metrics["models"]
    cal = metrics["ngboost_calibration"]

    kpis = [
        ("indigo", "Typical Valuation Accuracy", f"{100 - models['EBM_NGBoost_Blend']['median_ape_pct']:.1f}%", f"Median error {models['EBM_NGBoost_Blend']['median_ape_pct']:.2f}%"),
        ("", "Explained Variance (Log R²)", f"{models['NGBoost_Probabilistic']['log_r2']:.4f}", "5-fold out-of-fold validation"),
        ("", "80% Fair-Band Coverage", f"{cal['blend_calibrated_80pct_coverage']:.1f}%", "Conformal-calibrated reliability"),
        ("", "Collateral Floor Breach", f"{cal['blend_leasing_15th_pct_floor_empirical_breach']:.1f}%", "Target: 15.0% downside risk"),
    ]
    md(
        '<div class="sgrid">'
        + "".join(
            f'<div class="scard {cls}"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div><div class="s">{esc(s)}</div></div>'
            for cls, k, v, s in kpis
        )
        + "</div>"
    )

    c1, c2 = st.columns([1.08, 0.92], gap="medium")
    with c1:
        with st.container(key="box_importance"):
            md(card_title("Top drivers of Sri Lankan vehicle prices", "Relative feature importance learned from live market listings"))
            order = list(np.argsort(term_scores)[-12:])
            n = len(order)
            colors = ["#4f46e5" if i >= n - 4 else "#cbd5e1" for i in range(n)]
            fig = go.Figure(
                go.Bar(
                    y=[format_term_name(term_names[i]) for i in order],
                    x=[term_scores[i] for i in order],
                    orientation="h",
                    marker=dict(color=colors, cornerradius=5),
                    hovertemplate="%{y}<br>Importance %{x:.4f}<extra></extra>",
                )
            )
            style_fig(fig, 360)
            fig.update_yaxes(showgrid=False, tickfont=dict(size=11, color="#334155"))
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key="ch_importance")
    with c2:
        with st.container(key="box_premiums"):
            md(card_title("Condition & fuel price premiums", "Multiplicative premium or discount vs. market baseline"))
            cond_s = shapes["condition"]
            fuel_s = shapes["fuel"]
            labels = [f"{c}" for c in cond_s["x"]] + [f"{f}" for f in fuel_s["x"]]
            groups = ["Condition"] * len(cond_s["x"]) + ["Fuel"] * len(fuel_s["x"])
            vals = list((np.exp(np.asarray(cond_s["scores"])) - 1.0) * 100.0) + list(
                (np.exp(np.asarray(fuel_s["scores"])) - 1.0) * 100.0
            )
            fig = go.Figure(
                go.Bar(
                    y=[f"{g} · {l}" for g, l in zip(groups, labels)],
                    x=vals,
                    orientation="h",
                    marker=dict(color=["#10b981" if v >= 0 else "#f43f5e" for v in vals], cornerradius=5),
                    text=[f"{v:+.1f}%" for v in vals],
                    textposition="outside",
                    textfont=dict(size=11, color="#334155"),
                    hovertemplate="%{y}: %{x:+.2f}%<extra></extra>",
                )
            )
            style_fig(fig, 360)
            span = max(abs(min(vals)), abs(max(vals))) * 1.35
            fig.update_xaxes(range=[-span, span], ticksuffix="%")
            fig.update_yaxes(showgrid=False, autorange="reversed", tickfont=dict(size=11, color="#334155"))
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key="ch_premiums")

    st.markdown("")
    g1, g2, g3 = st.columns(3, gap="medium")
    with g1:
        with st.container(key="box_age"):
            md(card_title("Age depreciation curve", "Value retention across vehicle age"))
            st.plotly_chart(
                plot_curve(shapes["vehicle_age"], "Vehicle age (years)", 0, 35), width="stretch", config=PLOTLY_CONFIG, key="ch_age"
            )
    with g2:
        with st.container(key="box_mileage"):
            md(card_title("Odometer mileage decay", "Price impact by total mileage"))
            st.plotly_chart(
                plot_curve(shapes["mileage_km"], "Mileage ('000 km)", 0, 300, 0.001),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="ch_mileage",
            )
    with g3:
        with st.container(key="box_cc"):
            md(card_title("Engine cc & excise slabs", "Jumps at 1.0L, 1.5L & 2.0L tax cliffs"))
            st.plotly_chart(
                plot_curve(shapes["engine_cc"], "Engine capacity (cc)", 550, 3500, 1.0, [(1000, "1.0L"), (1500, "1.5L"), (2000, "2.0L")]),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="ch_cc",
            )

    md('<div class="sec-head"><div class="sec-title">5-Fold Cross-Validation Benchmark</div>'
       '<div class="sec-note">Zero data leakage · fold-internal target & one-hot encoding</div></div>')
    b1, b2 = st.columns([1.35, 0.65], gap="medium")
    with b1:
        with st.container(key="box_bench"):
            best_key = min(models, key=lambda k: models[k]["mape_pct"])
            rows = []
            for key, (label, tag) in MODEL_LABELS.items():
                m = models[key]
                tag_cls = "tag" if tag == "Production" else "tag soft"
                row_cls = ' class="best"' if key == best_key else ""
                rows.append(
                    f"<tr{row_cls}><td>{esc(label)}<span class=\"{tag_cls}\">{esc(tag)}</span></td>"
                    f"<td>{m['log_r2']:.4f}</td><td>{m['log_rmse']:.4f}</td><td>{m['mape_pct']:.2f}%</td>"
                    f"<td>{m['median_ape_pct']:.2f}%</td><td>{lkr_m(m['mae_lkr'])}</td><td>{lkr_m(m['rmse_lkr'])}</td></tr>"
                )
            md(
                '<table class="tbl"><thead><tr><th>Model</th><th>Log R²</th><th>Log RMSE</th><th>MAPE</th>'
                "<th>MedAPE</th><th>MAE</th><th>RMSE</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
            )
    with b2:
        with st.container(key="box_reliability"):
            md(card_title("Uncertainty calibration", "Nominal vs. actual band coverage"))
            rel = cal["reliability_curve"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color="#cbd5e1", dash="dash"), name="Ideal"))
            fig.add_trace(
                go.Scatter(
                    x=[p["nominal_pct"] for p in rel],
                    y=[p["raw_empirical_pct"] for p in rel],
                    mode="lines+markers",
                    line=dict(color="#f43f5e", width=2),
                    name="Raw",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[p["nominal_pct"] for p in rel],
                    y=[p["calibrated_empirical_pct"] for p in rel],
                    mode="lines+markers",
                    line=dict(color="#4f46e5", width=2.6),
                    name="Calibrated",
                )
            )
            style_fig(fig, 240, show_legend=True)
            fig.update_xaxes(ticksuffix="%", range=[0, 100])
            fig.update_yaxes(ticksuffix="%", range=[0, 100])
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key="ch_reliability")


def shift_scan_page(delta, n_pages):
    st.session_state["scan_page"] = int(np.clip(st.session_state.get("scan_page", 1) + delta, 1, max(n_pages, 1)))


def render_scanner_listings(oof_df):
    fcol, gcol = st.columns([0.28, 0.72], gap="medium")
    brand_counts = oof_df["brand"].value_counts()

    with fcol:
        with st.container(key="box_filters"):
            md(card_title("Filter marketplace", "Search by deal status, fuel, price, or district"))
            query = st.text_input("Search", key="scan_q", placeholder="Search brand or model…", label_visibility="collapsed")
            preset = st.pills("Deal filter", ["Best deals", "Overpriced", "Fair priced", "All"], key="scan_preset", default="Best deals") or "All"
            fuels = st.pills("Fuel type", FUEL_ORDER, selection_mode="multi", key="scan_fuel")
            conds = st.pills("Condition", CONDITIONS, selection_mode="multi", key="scan_cond")

            md('<div class="flabel">Price · LKR millions</div>')
            price_rng = st.slider(
                "Price range",
                min_value=0.5,
                max_value=100.0,
                value=(0.5, 100.0),
                step=0.5,
                key="scan_price",
                label_visibility="collapsed",
                format="%.1fM",
            )
            districts = st.multiselect(
                "District", sorted(oof_df["location"].unique().tolist()), key="scan_dist", placeholder="All 25 districts"
            )
            md('<div class="flabel">Brands</div>')
            with st.container(height=200, border=False, key="brandlist"):
                for brand, cnt in brand_counts.items():
                    st.checkbox(f"{brand} :gray[{cnt:,}]", key=f"scan_b_{brand}")

    sel_brands = [b for b in brand_counts.index if st.session_state.get(f"scan_b_{b}")]
    filtered = oof_df
    if query:
        q = query.strip().lower()
        hay = (filtered["brand"] + " " + filtered["model"] + " " + filtered["title"].astype(str)).str.lower()
        filtered = filtered[hay.str.contains(q, regex=False)]
    if fuels:
        filtered = filtered[filtered["fuel"].isin(fuels)]
    if conds:
        filtered = filtered[filtered["condition"].isin(conds)]
    if sel_brands:
        filtered = filtered[filtered["brand"].isin(sel_brands)]
    if districts:
        filtered = filtered[filtered["location"].isin(districts)]
    hi_cap = np.inf if price_rng[1] >= 100.0 else price_rng[1] * 1e6
    filtered = filtered[(filtered["price_lkr"] >= price_rng[0] * 1e6) & (filtered["price_lkr"] <= hi_cap)]
    if preset == "Best deals":
        filtered = filtered[filtered["verdict"] == "Underpriced Deal"]
    elif preset == "Overpriced":
        filtered = filtered[filtered["verdict"] == "Overpriced Alert"]
    elif preset == "Fair priced":
        filtered = filtered[filtered["verdict"] == "Fair Market Price"]

    with gcol:
        h1, h2 = st.columns([0.66, 0.34])
        with h1:
            md(f'<div class="sec-title" style="margin:0;padding-top:4px">{esc(preset)} <span>({len(filtered):,})</span></div>')
        with h2:
            sort_by = st.selectbox(
                "Sort",
                ["Recommended", "Price: low to high", "Price: high to low", "Newest first", "Lowest mileage"],
                key="scan_sort",
                label_visibility="collapsed",
            )

        if sort_by == "Price: low to high":
            filtered = filtered.sort_values("price_lkr")
        elif sort_by == "Price: high to low":
            filtered = filtered.sort_values("price_lkr", ascending=False)
        elif sort_by == "Newest first":
            filtered = filtered.sort_values(["year", "mileage_km"], ascending=[False, True])
        elif sort_by == "Lowest mileage":
            filtered = filtered.sort_values("mileage_km")
        elif preset == "Overpriced":
            filtered = filtered.sort_values("overprice_z", ascending=False)
        elif preset == "Fair priced":
            filtered = filtered.sort_values("overprice_z", key=lambda s: s.abs())
        else:
            filtered = filtered.sort_values("overprice_z")

        signature = repr((query, preset, tuple(fuels or []), tuple(conds or []), tuple(price_rng), tuple(sel_brands), tuple(districts), sort_by))
        if st.session_state.get("scan_sig") != signature:
            st.session_state["scan_sig"] = signature
            st.session_state["scan_page"] = 1
        n_pages = max(1, int(np.ceil(len(filtered) / PAGE_SIZE)))
        page = int(np.clip(st.session_state.get("scan_page", 1), 1, n_pages))
        chunk = filtered.iloc[(page - 1) * PAGE_SIZE: page * PAGE_SIZE]

        if chunk.empty:
            md('<div class="empty">No listings match your filters. Try clearing a filter or widening the price slider.</div>')
        else:
            cards = []
            for i, (_, row) in enumerate(chunk.iterrows()):
                variant, badge = "", ""
                if page == 1 and i == 0 and sort_by == "Recommended":
                    if preset in ("Best deals", "All") and row["verdict"] == "Underpriced Deal":
                        variant, badge = "hl", "Top Deal"
                    elif preset == "Overpriced":
                        variant, badge = "hlr", "Highest Markup"
                cards.append(listing_card_html(row, variant, badge))
            md(f'<div class="lgrid">{"".join(cards)}</div>')

        p1, p2, p3 = st.columns([0.3, 0.4, 0.3])
        with p1:
            st.button("Previous", icon=":material/arrow_back:", key="scan_prev", disabled=page <= 1, on_click=shift_scan_page, args=(-1, n_pages), width="stretch")
        with p2:
            md(f'<div class="pager">Page <b>{page}</b> of {n_pages}</div>')
        with p3:
            st.button("Next", icon=":material/arrow_forward:", icon_position="right", key="scan_next", disabled=page >= n_pages, on_click=shift_scan_page, args=(1, n_pages), width="stretch")


def render_scanner_integrity(qr):
    qb = qr["quarantine_breakdown"]
    kpis = [
        ("", "Raw Scraped Ads", f"{qr['total_raw_rows']:,}", "ikman.lk cars + vans"),
        ("", "Passenger Cars", f"{qr['raw_passenger_cars']:,}", "Vans excluded (missing specs)"),
        ("indigo", "Verified Clean Cars", f"{qr['verified_clean_rows']:,}", f"{qr['car_retention_rate_pct']:.2f}% retention rate"),
        ("", "Quarantined Ads", f"{qr['quarantined_rows']:,}", "Logged with audit reasons"),
    ]
    md(
        '<div class="sgrid">'
        + "".join(
            f'<div class="scard {cls}"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div><div class="s">{esc(s)}</div></div>'
            for cls, k, v, s in kpis
        )
        + "</div>"
    )

    gate_keys = [k for k in qb if k not in ("EXCLUDED_VANS_INCOMPLETE_SCHEMA", "DUPLICATE_VEHICLE_LISTING", "EXTREME_COHORT_PRICE_TYPO")]
    after_gates = qr["raw_passenger_cars"] - sum(qb[k] for k in gate_keys)
    after_dedup = after_gates - qb.get("DUPLICATE_VEHICLE_LISTING", 0)
    stages = ["Raw listings", "Passenger cars", "Bounds & tax floor", "Deduplicated", "Verified clean"]
    values = [qr["total_raw_rows"], qr["raw_passenger_cars"], after_gates, after_dedup, qr["verified_clean_rows"]]

    c1, c2 = st.columns([0.5, 0.5], gap="medium")
    with c1:
        with st.container(key="box_funnel"):
            md(card_title("5-layer verification funnel", "Listings retained at each quality gate"))
            fig = go.Figure(
                go.Funnel(
                    y=stages,
                    x=values,
                    textinfo="value+percent initial",
                    marker=dict(color=["#cbd5e1", "#94a3b8", "#64748b", "#6366f1", "#4f46e5"]),
                    connector=dict(line=dict(color="#e5e7eb", width=1)),
                    textfont=dict(color="#ffffff", size=12),
                )
            )
            style_fig(fig, 300)
            fig.update_yaxes(showgrid=False, tickfont=dict(size=11, color="#334155"))
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key="ch_funnel")
    with c2:
        with st.container(key="box_quarantine"):
            md(card_title("Quarantine breakdown", f"{qr['quarantined_rows']:,} excluded ads by reason"))
            items = sorted(qb.items(), key=lambda kv: kv[1])
            fig = go.Figure(
                go.Bar(
                    y=[QUARANTINE_LABELS.get(k, k) for k, _ in items],
                    x=[v for _, v in items],
                    orientation="h",
                    marker=dict(color="#fb7185", cornerradius=5),
                    text=[f"{v:,}" for _, v in items],
                    textposition="outside",
                    textfont=dict(size=11, color="#334155"),
                    hovertemplate="%{y}: %{x:,}<extra></extra>",
                )
            )
            style_fig(fig, 300)
            fig.update_yaxes(showgrid=False, tickfont=dict(size=11, color="#334155"))
            fig.update_xaxes(range=[0, max(qb.values()) * 1.18])
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key="ch_quarantine")

    st.markdown("")
    c3, c4 = st.columns([0.42, 0.58], gap="medium")
    with c3:
        with st.container(key="box_repairs"):
            md(card_title("Deterministic repairs", "Rule-based semantic fixes applied cleanly"))
            items = "".join(
                f'<div class="ritem"><span>{esc(REPAIR_LABELS.get(k, k))}</span><b>{int(v):,}</b></div>'
                for k, v in qr["deterministic_repairs"].items()
            )
            b = qr["verified_numeric_bounds"]
            items += (
                f'<div class="ritem"><span>Verified price bounds</span><b>{lkr_m(b["price_lkr_min"])} – {lkr_m(b["price_lkr_max"])}</b></div>'
                f'<div class="ritem"><span>Median price · mileage</span><b>{lkr_m(b["price_lkr_median"])} · {b["mileage_km_median"]:,.0f} km</b></div>'
                f'<div class="ritem"><span>Manufacture years</span><b>{b["year_min"]} – {b["year_max"]}</b></div>'
            )
            md(f'<div class="rlist">{items}</div>')
    with c4:
        with st.container(key="box_spot"):
            md(card_title("Live spot-check sample", "15 random verified listings from ikman.lk"))
            rows = "".join(
                f"<tr><td>{esc(r['title'])}</td><td>{int(r['year'])}</td><td>{esc(r['condition'])}</td>"
                f"<td>{lkr_m(r['price_lkr'])}</td><td><a href=\"{esc(r['url'])}\" target=\"_blank\" rel=\"noopener\">Verify ↗</a></td></tr>"
                for r in qr["manual_spot_check_urls"]
            )
            md(
                '<table class="tbl"><thead><tr><th>Listing</th><th>Year</th><th>Condition</th><th>Price</th><th>Source</th></tr></thead>'
                f"<tbody>{rows}</tbody></table>"
            )


def render_page_scanner(oof_df, quality_report):
    render_page_bar(
        "Live Market Deal Scanner & Data Audit",
        "Discover underpriced bargains or overpriced listings across Sri Lanka",
    )
    st.session_state.setdefault("scan_view", "Marketplace Deals")
    view = st.segmented_control(
        "View",
        ["Marketplace Deals", "5-Layer Data Audit"],
        key="scan_view",
        label_visibility="collapsed",
    ) or "Marketplace Deals"
    st.markdown("")
    if view == "5-Layer Data Audit":
        render_scanner_integrity(quality_report)
    else:
        render_scanner_listings(oof_df)


def main():
    md(APP_CSS)
    preprocessor, ngb_model, ebm_model, metadata, metrics = load_models_and_metadata()
    oof_df, quality_report = load_audit_tables()

    ensure_vehicle_state(metadata)

    nav_col, main_col = st.columns([0.19, 0.81], gap="medium")
    with nav_col:
        render_left_rail(metadata)
    with main_col:
        page = st.session_state.get("nav_page", "valuation")
        if page == "leasing":
            render_page_leasing(preprocessor, ngb_model, ebm_model, metadata, metrics)
        elif page == "insights":
            render_page_insights(ebm_model, metrics)
        elif page == "scanner":
            render_page_scanner(oof_df, quality_report)
        else:
            render_page_valuation(preprocessor, ngb_model, ebm_model, metadata, oof_df)


if __name__ == "__main__":
    main()
