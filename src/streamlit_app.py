"""Smart Email Filter — Interface web de style Gmail (Material Icons) avec triage à 3 voies."""

import json
import os
import re
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from email import policy
from email.errors import MessageError
from email.parser import BytesParser
from email.utils import parseaddr
from html import escape
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import dotenv_values
from openai import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)

from trec07_data import _extract_body, _normalize
from trec07_train_app import DEFAULT_MODEL_PATH, load_app_classifier
from trec07_triage_agent import DEFAULT_MODEL, triage_email
from trec07_web_db import TriageStore


ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("TREC07_DB_PATH", ROOT / ".triage" / "analytics.sqlite3"))
MODEL_PATH = Path(os.getenv("TREC07_MODEL_PATH", DEFAULT_MODEL_PATH))
BENCHMARK_PATH = ROOT / "experiments" / "results" / "paper_results.json"

ACTIONS = {
    "boite_reception": "Boîte de réception",
    "a_verifier": "À vérifier",
    "spam": "Spam",
}
ACTION_PILL = {
    "boite_reception": {"label": "Boîte de réception", "bg": "#E6F4EA", "fg": "#137333", "ico": "check_circle"},
    "a_verifier": {"label": "À vérifier", "bg": "#FEF7E0", "fg": "#B06000", "ico": "gpp_maybe"},
    "spam": {"label": "Spam", "bg": "#FCE8E6", "fg": "#C5221F", "ico": "report"},
    "pending": {"label": "En attente", "bg": "#F1F3F4", "fg": "#5F6368", "ico": "schedule"},
}
MODES = {"local": "Local · ~15 ms", "openai": "OpenAI · gpt-5.4-mini"}
MODES_SHORT = {"local": "Local", "openai": "OpenAI"}
AVATAR_COLORS = ["#1A73E8", "#188038", "#D93025", "#E37400", "#8430CE", "#007B83", "#B80672"]

SEED_MESSAGES = [
    {
        "uid": "msg1",
        "sender_name": "Linux Kernel Review",
        "sender": "dev-review@kernel.org",
        "reply_to": "dev-review@kernel.org",
        "time": "10:42",
        "subject": "Linux kernel patch review",
        "body": (
            "I tested the kernel patch on the development branch. "
            "The build succeeds and the test suite passes without regressions. "
            "Please merge when ready."
        ),
        "pre_triage": True,
    },
    {
        "uid": "msg2",
        "sender_name": "Analytics Cloud Partners",
        "sender": "partners@analytics-cloud.io",
        "reply_to": "demo@analytics-cloud.io",
        "time": "10:18",
        "subject": "Partner invitation",
        "body": (
            "We invite your research team to try our new analytics platform "
            "with free starter credits and a live demo next Thursday."
        ),
        "pre_triage": True,
    },
    {
        "uid": "msg3",
        "sender_name": "Security Alert",
        "sender": "security-alert@bank-verify-now.xyz",
        "reply_to": "claims-2026@freemail-drop.ru",
        "time": "09:55",
        "subject": "Urgent: claim your free pharmaceutical discount now",
        "body": (
            "Congratulations! Click http://198.51.100.24/offer now to claim "
            "your 80% discount on online pills and instant cash bonus. "
            "Limited time offer, act immediately!"
        ),
        "pre_triage": True,
    },
    {
        "uid": "msg4",
        "sender_name": "R-help Mailing List",
        "sender": "r-help@stat.math.ethz.ch",
        "reply_to": "r-help@stat.math.ethz.ch",
        "time": "09:30",
        "subject": "Re: [R] Linear regression confidence intervals",
        "body": (
            "Hi everyone, I am fitting a linear regression model in R and want "
            "to compute 95% confidence intervals for the predicted values using "
            "predict.lm(). Thanks for your help!"
        ),
        "pre_triage": False,
    },
    {
        "uid": "msg5",
        "sender_name": "Zineb BOUSBAA (FST)",
        "sender": "z.bousbaa@uca.ma",
        "reply_to": "z.bousbaa@uca.ma",
        "time": "08:50",
        "subject": "RDV salle B12",
        "body": "Bonjour, RDV demain 14h FST.",
        "pre_triage": False,
    },
    {
        "uid": "msg6",
        "sender_name": "VIP Rewards",
        "sender": "winner@vip-bonus-now.top",
        "reply_to": "payout@fast-claim.xyz",
        "time": "23 déc.",
        "subject": "Exclusive VIP casino bonus waiting for you",
        "body": (
            "Winner notification! Claim your 5000 USD free casino bonus right now "
            "at http://bit.ly/vip-cash-bonus before midnight. Guaranteed payout, "
            "click immediately!"
        ),
        "pre_triage": False,
    },
    {
        "uid": "msg7",
        "sender_name": "Équipe NLP IRSI 3",
        "sender": "team-nlp@fstg-marrakech.ma",
        "reply_to": "team-nlp@fstg-marrakech.ma",
        "time": "23 déc.",
        "subject": "Re: Weekly NLP project sync and dataset notes",
        "body": (
            "Hi team, I pushed the updated evaluation notebook and the confusion "
            "matrices to the repository. Let us review the results during "
            "tomorrow afternoon meeting."
        ),
        "pre_triage": False,
    },
]

COMPOSE_PRESETS = {
    "legit": SEED_MESSAGES[0],
    "review": SEED_MESSAGES[1],
    "spam": SEED_MESSAGES[2],
    "short_fr": SEED_MESSAGES[4],
}

_URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)
_IP_HOST_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
_RISKY_TLDS = {
    ".xyz", ".top", ".click", ".gq", ".tk", ".ml", ".cf", ".ga",
    ".work", ".loan", ".zip", ".mov", ".ru", ".cn", ".biz",
}
_SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "ow.ly", "rb.gy", "is.gd", "shorturl.at"}
_URGENCY_RE = re.compile(
    r"\b(?:urgent|immediately|verify your account|suspended|click now|"
    r"act now|limited time|password|guaranteed payout|winner notification|"
    r"confirmer votre compte|compte suspendu)\b",
    re.IGNORECASE,
)

GMAIL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&family=Plus+Jakarta+Sans:wght@500;600;700&family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20,400,0,0&display=swap');

html, body, [class*="css"] {
    font-family: 'Roboto', 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    color: #1F1F1F;
}
.gm-ico {
    font-family: 'Material Symbols Outlined' !important;
    font-weight: normal;
    font-style: normal;
    line-height: 1;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    vertical-align: middle;
    user-select: none;
}

/* Hide ONLY Streamlit's Deploy/MainMenu chrome — NEVER hide stToolbar (which hosts stExpandSidebarButton!) */
#MainMenu, footer, [data-testid="stMainMenu"], [data-testid="stToolbarActions"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], [data-testid="stAppDeployButton"] {
    display: none !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    overflow: visible !important;
    pointer-events: none !important;
}
[data-testid="stToolbar"] {
    background: transparent !important;
    pointer-events: none !important;
    overflow: visible !important;
}
header[data-testid="stHeader"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"] {
    pointer-events: auto !important;
    visibility: visible !important;
    opacity: 1 !important;
}
/* Floating Material button pinned at BOTTOM-LEFT to hide/reopen the menu */
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"] {
    position: fixed !important;
    top: auto !important;
    bottom: 1.15rem !important;
    left: 0.95rem !important;
    z-index: 1000005 !important;
    background: #FFFFFF !important;
    border: 1px solid #DADCE0 !important;
    border-radius: 999px !important;
    width: 2.55rem !important;
    height: 2.55rem !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: 0 2px 6px rgba(60, 64, 67, 0.22) !important;
    color: #444746 !important;
    cursor: pointer !important;
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
    transition: background-color 0.14s ease, box-shadow 0.14s ease !important;
}
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stSidebarCollapsedControl"]:hover,
[data-testid="stSidebarCollapseButton"]:hover {
    background: #E8F0FE !important;
    color: #0B57D0 !important;
    box-shadow: 0 3px 10px rgba(11, 87, 208, 0.24) !important;
}
[data-testid="stExpandSidebarButton"] button,
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button {
    background: transparent !important;
    border: none !important;
    color: #444746 !important;
    width: 100% !important;
    height: 100% !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}

.stApp {
    background-color: #F6F8FC !important;
}
[data-testid="stMainBlockContainer"] {
    max-width: 100% !important;
    padding: 0.72rem 1.35rem 1.8rem 0.65rem !important;
}

/* Gmail Left Navigation Sidebar (light #F6F8FC seamless rail) */
section[data-testid="stSidebar"] {
    background-color: #F6F8FC !important;
    border-right: none !important;
}
section[data-testid="stSidebar"][aria-expanded="true"] {
    min-width: 256px !important;
    max-width: 268px !important;
}
[data-testid="stSidebarHeader"] {
    height: 0 !important;
    min-height: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    overflow: visible !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding: 0.7rem 0.65rem 4.2rem 0.5rem !important;
}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.1rem !important;
}

/* Gmail brand lockup */
.gm-brand {
    display: flex;
    align-items: center;
    gap: 0.58rem;
    padding: 0.15rem 0.45rem 0.65rem;
}
.gm-logo-box {
    width: 30px;
    height: 22px;
    border-radius: 5px;
    background: #FFFFFF;
    border: 1px solid #DADCE0;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 auto;
    box-shadow: 0 1px 2px rgba(60, 64, 67, 0.08);
}
.gm-logo-m {
    font-family: 'Plus Jakarta Sans', 'Roboto', sans-serif;
    font-weight: 800;
    font-size: 0.92rem;
    background: linear-gradient(135deg, #4285F4 0%, #EA4335 45%, #FBBC04 75%, #34A853 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1;
}
.gm-brand-text {
    font-family: 'Plus Jakarta Sans', 'Roboto', sans-serif;
    font-size: 1.28rem;
    font-weight: 600;
    color: #444746;
    letter-spacing: -0.02em;
}

/* Gmail Sidebar folder pills (excluding Compose button) */
section[data-testid="stSidebar"] .stElementContainer:not(.st-key-gm_compose_btn) .stButton,
section[data-testid="stSidebar"] .stElementContainer:not(.st-key-gm_compose_btn) .stButton > button {
    width: 100% !important;
}
section[data-testid="stSidebar"] .stElementContainer:not(.st-key-gm_compose_btn) .stButton > button {
    justify-content: flex-start !important;
    text-align: left !important;
    background: transparent !important;
    border: none !important;
    border-radius: 0 24px 24px 0 !important;
    padding: 0.36rem 0.85rem 0.36rem 0.9rem !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    color: #202124 !important;
    min-height: 2rem !important;
    box-shadow: none !important;
    gap: 0.55rem !important;
}
section[data-testid="stSidebar"] .stElementContainer:not(.st-key-gm_compose_btn) .stButton > button:hover {
    background-color: #EAEFF7 !important;
}
section[data-testid="stSidebar"] .stElementContainer:not(.st-key-gm_compose_btn) .stButton > button[kind="primary"] {
    background-color: #D3E3FD !important;
    color: #001D35 !important;
    font-weight: 700 !important;
}
section[data-testid="stSidebar"] .stElementContainer:not(.st-key-gm_compose_btn) .stButton > button > div,
section[data-testid="stSidebar"] .stElementContainer:not(.st-key-gm_compose_btn) .stButton > button [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] .stElementContainer:not(.st-key-gm_compose_btn) .stButton > button p {
    width: 100% !important;
    text-align: left !important;
    justify-content: flex-start !important;
    font-size: 0.86rem !important;
    margin: 0 !important;
}

/* Iconic Gmail sky-blue Compose button */
section[data-testid="stSidebar"] .st-key-gm_compose_btn .stButton > button {
    background-color: #C2E7FF !important;
    color: #001D35 !important;
    border: none !important;
    border-radius: 16px !important;
    padding: 0.8rem 1.25rem !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(0, 29, 53, 0.14) !important;
    justify-content: flex-start !important;
    width: auto !important;
    min-width: 192px !important;
    margin: 0.05rem 0 0.65rem 0.25rem !important;
    gap: 0.55rem !important;
    transition: box-shadow 0.15s ease, background-color 0.15s ease !important;
}
section[data-testid="stSidebar"] .st-key-gm_compose_btn .stButton > button:hover {
    background-color: #B4E0FE !important;
    box-shadow: 0 3px 8px rgba(0, 29, 53, 0.22) !important;
}

.gm-sb-heading {
    font-size: 0.78rem;
    font-weight: 600;
    color: #444746;
    padding: 0.55rem 0.85rem 0.2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.gm-sb-card {
    background: #FFFFFF;
    border: 1px solid #E1E6EF;
    border-radius: 12px;
    padding: 0.58rem 0.78rem;
    margin: 0.4rem 0.2rem 0;
    font-size: 0.76rem;
    color: #444746;
    line-height: 1.5;
}
.gm-dot-live {
    display: inline-block;
    width: 0.5rem;
    height: 0.5rem;
    border-radius: 999px;
    background: #188038;
    margin-right: 0.4rem;
}

/* Gmail Top Search Bar (rounded #E9EEF6 pill) */
.st-key-gm_search_box input {
    background-color: #E9EEF6 !important;
    border: 1px solid transparent !important;
    border-radius: 28px !important;
    padding: 0.68rem 1.15rem !important;
    font-size: 0.93rem !important;
    color: #1F1F1F !important;
    box-shadow: none !important;
}
.st-key-gm_search_box input:focus {
    background-color: #FFFFFF !important;
    border-color: #D2E3FC !important;
    box-shadow: 0 1px 4px rgba(32, 33, 36, 0.2) !important;
}
.st-key-gm_search_box [data-baseweb="input"] {
    background: transparent !important;
    border: none !important;
}

.gm-header-right {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.5rem;
    padding-top: 0.12rem;
}
.gm-engine-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: #E9EEF6;
    color: #1F1F1F;
    font-size: 0.78rem;
    font-weight: 500;
    padding: 0.35rem 0.78rem;
    border-radius: 999px;
    white-space: nowrap;
}
.gm-avatar-me {
    width: 2.15rem;
    height: 2.15rem;
    border-radius: 999px;
    background: #0B57D0;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 0.82rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 auto;
}

/* Main White Rounded Gmail Canvas Card */
.st-key-gm_main_card {
    background: #FFFFFF !important;
    border-radius: 16px !important;
    border: 1px solid #E8EDF4 !important;
    padding: 0.4rem 0.5rem 1.25rem !important;
    box-shadow: 0 1px 3px rgba(60, 64, 67, 0.06) !important;
    min-height: 78vh;
}

/* Compact Compose / Import Dialog (let Streamlit width="small" manage exact responsive inner width) */
[data-testid="stDialog"] [role="dialog"] {
    border-radius: 16px !important;
}

/* Gmail Inbox Icon Toolbar (right-aligned compact Material icon buttons) */
.st-key-gm_toolbar {
    padding: 0.15rem 0.55rem 0.25rem !important;
}
.st-key-gm_toolbar [data-testid="stHorizontalBlock"] {
    gap: 0.3rem !important;
    align-items: center !important;
}
.st-key-gm_toolbar button {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 999px !important;
    color: #444746 !important;
    width: 2.2rem !important;
    min-width: 2.2rem !important;
    height: 2.2rem !important;
    min-height: 2.2rem !important;
    padding: 0 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
}
.st-key-gm_toolbar button:hover {
    background: #F1F3F4 !important;
    color: #1F1F1F !important;
}
.st-key-gm_toolbar button[kind="primary"] {
    background: #0B57D0 !important;
    color: #FFFFFF !important;
    box-shadow: 0 1px 3px rgba(11, 87, 208, 0.25) !important;
}
.st-key-gm_toolbar button[kind="primary"]:hover {
    background: #0842A0 !important;
    color: #FFFFFF !important;
}
.gm-queue-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.25rem 0.68rem;
    border-radius: 999px;
}
.gm-queue-pending {
    background: #E8F0FE;
    color: #1967D2;
}
.gm-queue-done {
    background: #E6F4EA;
    color: #137333;
}

/* Thread Action Toolbar (icon + label pill buttons) */
.st-key-gm_thread_toolbar button {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 999px !important;
    color: #444746 !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    padding: 0.32rem 0.78rem !important;
    min-height: 2.05rem !important;
}
.st-key-gm_thread_toolbar button:hover {
    background: #F1F3F4 !important;
}
.st-key-gm_thread_toolbar button[kind="primary"] {
    background: #0B57D0 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
}
.st-key-gm_thread_toolbar button[kind="primary"]:hover {
    background: #0842A0 !important;
}
.gm-range-txt {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.3rem;
    font-size: 0.78rem;
    color: #5F6368;
    padding-top: 0.1rem;
    padding-right: 0.35rem;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}

/* Gmail Category Tabs */
.st-key-gm_cat_tabs {
    border-bottom: 1px solid #ECEFF1;
    margin-bottom: 0 !important;
    padding-bottom: 0 !important;
}
.st-key-gm_cat_tabs button {
    background: transparent !important;
    border: none !important;
    border-bottom: 3px solid transparent !important;
    border-radius: 0 !important;
    color: #444746 !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    padding: 0.72rem 0.9rem !important;
    justify-content: flex-start !important;
    min-height: 3.05rem !important;
    box-shadow: none !important;
    gap: 0.55rem !important;
}
.st-key-gm_cat_tabs button:hover {
    background: #F4F6F9 !important;
}
.st-key-gm_cat_tabs button[kind="primary"] {
    color: #0B57D0 !important;
    font-weight: 600 !important;
    border-bottom: 3px solid #0B57D0 !important;
    background: transparent !important;
}

/* TRUE GMAIL SINGLE-LINE EMAIL ROWS */
.st-key-gm_inbox_rows [data-testid="stVerticalBlock"] {
    gap: 0 !important;
}
.st-key-gm_inbox_rows .stButton,
.st-key-gm_inbox_rows button {
    width: 100% !important;
}
.st-key-gm_inbox_rows button {
    border: none !important;
    border-bottom: 1px solid #ECEFF1 !important;
    border-radius: 0 !important;
    padding: 0.56rem 0.95rem !important;
    min-height: 2.65rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    box-shadow: none !important;
    transition: box-shadow 0.08s ease !important;
}
.st-key-gm_inbox_rows button[kind="secondary"] {
    background: #F2F6FC !important;
    color: #202124 !important;
}
.st-key-gm_inbox_rows button[kind="primary"] {
    background: #FFFFFF !important;
    color: #1F1F1F !important;
}
.st-key-gm_inbox_rows button:hover {
    box-shadow: inset 1px 0 0 #DADCE0, inset -1px 0 0 #DADCE0,
                0 1px 2px 0 rgba(60, 64, 67, 0.28),
                0 1px 3px 1px rgba(60, 64, 67, 0.14) !important;
    z-index: 3 !important;
    position: relative !important;
}
.st-key-gm_inbox_rows button > div,
.st-key-gm_inbox_rows button [data-testid="stMarkdownContainer"],
.st-key-gm_inbox_rows button [data-testid="stMarkdownContainer"] p {
    width: 100% !important;
    text-align: left !important;
    justify-content: flex-start !important;
    font-size: 0.875rem !important;
    margin: 0 !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    line-height: 1.45 !important;
}

/* Gmail Thread Reading View */
.gm-thread-wrap { padding: 0.55rem 1.35rem 1rem; }
.gm-thread-head {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.65rem;
    margin: 0.35rem 0 1rem;
}
.gm-thread-subject {
    font-family: 'Plus Jakarta Sans', 'Roboto', sans-serif;
    font-size: 1.42rem;
    font-weight: 500;
    color: #1F1F1F;
    margin: 0;
}
.gm-label-pill {
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 6px;
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
}
.gm-sender-row {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: 1.15rem;
    flex-wrap: wrap;
}
.gm-sender-left { display: flex; align-items: center; gap: 0.85rem; }
.gm-sender-avatar {
    width: 2.55rem;
    height: 2.55rem;
    border-radius: 999px;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 0.95rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 auto;
}
.gm-sender-name { font-size: 0.92rem; font-weight: 700; color: #1F1F1F; }
.gm-sender-addr { font-size: 0.78rem; color: #5F6368; font-weight: 400; margin-left: 0.35rem; }
.gm-sender-sub { font-size: 0.78rem; color: #5F6368; margin-top: 0.12rem; }
.gm-warn-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    margin-left: 0.45rem;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.1rem 0.48rem;
    border-radius: 4px;
    background: #FCE8E6;
    color: #C5221F;
}
.gm-mail-body {
    font-size: 0.95rem;
    line-height: 1.65;
    color: #202124;
    padding: 0.2rem 0 1.25rem 3.4rem;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    border-bottom: 1px solid #ECEFF1;
    margin-bottom: 1.15rem;
}

/* Gmail AI Diagnostic Card */
.gm-ai-card {
    background: #F8FAFD;
    border: 1px solid #DCE6F7;
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin: 0 0 1rem 3.4rem;
}
.gm-ai-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.8rem;
    flex-wrap: wrap;
    margin-bottom: 0.85rem;
}
.gm-ai-title {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.95rem;
    font-weight: 700;
    color: #001D35;
}
.gm-sig-row {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.65rem;
    margin-bottom: 0.85rem;
}
.gm-sig-box {
    background: #FFFFFF;
    border: 1px solid #E3E9F3;
    border-radius: 10px;
    padding: 0.6rem 0.78rem;
}
.gm-sig-k {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #5F6368;
}
.gm-sig-v {
    font-size: 1rem;
    font-weight: 700;
    color: #1F1F1F;
    margin-top: 0.15rem;
    font-variant-numeric: tabular-nums;
}
.gm-dots { display: flex; gap: 0.28rem; margin-top: 0.3rem; }
.gm-dot { width: 0.58rem; height: 0.58rem; border-radius: 999px; }
.gm-track {
    height: 0.38rem;
    background: #E8EAED;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 0.38rem;
}
.gm-fill { height: 100%; border-radius: 999px; }
.gm-ai-sec {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #5F6368;
    margin: 0.7rem 0 0.28rem;
}
.gm-ai-text {
    font-size: 0.88rem;
    line-height: 1.5;
    color: #202124;
    background: #FFFFFF;
    border: 1px solid #E8EDF4;
    border-radius: 8px;
    padding: 0.58rem 0.78rem;
}
.gm-kw-list { display: flex; flex-wrap: wrap; gap: 0.35rem; }
.gm-kw {
    background: #E8F0FE;
    color: #1967D2;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.18rem 0.58rem;
    border-radius: 999px;
}
.gm-meta-ul {
    list-style: none !important;
    padding: 0 !important;
    padding-left: 0 !important;
    margin: 0.25rem 0 0 0 !important;
    display: grid;
    gap: 0.36rem;
}
.gm-meta-li {
    display: flex;
    align-items: flex-start;
    gap: 0.5rem;
    font-size: 0.82rem;
    background: #FFFFFF;
    border: 1px solid #E8EDF4;
    border-radius: 8px;
    padding: 0.42rem 0.65rem;
    margin: 0 !important;
}
.gm-tag {
    font-size: 0.67rem;
    font-weight: 700;
    text-transform: uppercase;
    padding: 0.12rem 0.42rem;
    border-radius: 4px;
    flex: 0 0 auto;
    margin-top: 0.08rem;
}
.gm-tag-ok { background: #E6F4EA; color: #137333; }
.gm-tag-warn { background: #FEF7E0; color: #B06000; }
.gm-tag-risk { background: #FCE8E6; color: #C5221F; }

/* KPI & Pipeline inside white Gmail card */
.gm-page-pad { padding: 0.75rem 1.25rem 0.5rem; }
.gm-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.75rem 0 1.15rem;
}
.gm-kpi {
    background: #F8FAFD;
    border: 1px solid #E3E9F3;
    border-top: 3px solid #0B57D0;
    border-radius: 12px;
    padding: 0.88rem 1rem;
}
.gm-kpi-k { font-size: 0.72rem; font-weight: 600; text-transform: uppercase; color: #5F6368; letter-spacing: 0.04em; }
.gm-kpi-v { font-size: 1.65rem; font-weight: 700; color: #1F1F1F; margin-top: 0.15rem; font-variant-numeric: tabular-nums; }
.gm-kpi-s { font-size: 0.77rem; color: #5F6368; margin-top: 0.12rem; }
.gm-pipe-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.75rem 0 1.1rem;
}
.gm-pipe {
    background: #F8FAFD;
    border: 1px solid #E3E9F3;
    border-radius: 12px;
    padding: 0.9rem 1rem;
}
.gm-pipe-num { font-size: 0.7rem; font-weight: 700; color: #0B57D0; text-transform: uppercase; letter-spacing: 0.06em; }
.gm-pipe-h { font-size: 0.98rem; font-weight: 700; color: #1F1F1F; margin: 0.2rem 0 0.4rem; }
.gm-pipe-p { font-size: 0.84rem; color: #444746; line-height: 1.5; }

@media (max-width: 900px) {
    .gm-mail-body, .gm-ai-card { padding-left: 0.5rem; margin-left: 0; }
    .gm-sig-row, .gm-kpi-grid, .gm-pipe-grid { grid-template-columns: 1fr; }
}
</style>
"""


def _mi(name: str, size: int = 16, color: str | None = None) -> str:
    """Render a crisp Google Material Symbol icon in HTML."""
    col_css = f"color:{color};" if color else ""
    return f'<span class="gm-ico" style="font-size:{size}px;{col_css}">{escape(name)}</span>'


class MissingOpenAIKey(ValueError):
    """OpenAI mode was requested without its server-side configuration."""


@st.cache_resource(show_spinner=False)
def cached_classifier(path, revision):
    return load_app_classifier(path)


@st.cache_data(show_spinner=False)
def load_benchmark_data():
    if not BENCHMARK_PATH.exists():
        return None
    try:
        return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _extract_domain(address: str) -> str:
    _, email_addr = parseaddr(address or "")
    if "@" not in email_addr:
        return ""
    return email_addr.rsplit("@", 1)[-1].strip().lower()


def _initials(name: str, address: str) -> str:
    source = (name or address or "?").strip()
    parts = [p for p in re.split(r"[\s@._-]+", source) if p]
    if len(parts) >= 2:
        return (parts[0][0] + parts[1][0]).upper()
    return source[:2].upper()


def _avatar_color(seed: str) -> str:
    return AVATAR_COLORS[sum(ord(c) for c in (seed or "a")) % len(AVATAR_COLORS)]


def inspect_metadata(sender: str, reply_to: str, subject: str, body: str) -> list[dict]:
    """Audit heuristique local des métadonnées et liens (exécuté en mémoire uniquement)."""
    findings: list[dict] = []
    sender_clean = (sender or "").strip()
    reply_clean = (reply_to or "").strip()
    sender_domain = _extract_domain(sender_clean)
    reply_domain = _extract_domain(reply_clean)

    if sender_clean:
        if not sender_domain:
            findings.append({
                "level": "warn",
                "tag": "Format",
                "text": "Adresse expéditrice non reconnue (format attendu : nom@domaine.ext).",
            })
        else:
            risky = any(sender_domain.endswith(tld) for tld in _RISKY_TLDS)
            findings.append({
                "level": "risk" if risky else "ok",
                "tag": "Domaine à risque" if risky else "Expéditeur",
                "text": (
                    f"Le domaine « {sender_domain} » utilise une extension fréquemment associée au spam."
                    if risky else
                    f"Domaine expéditeur : « {sender_domain} » (SPF/DKIM à vérifier côté serveur SMTP)."
                ),
            })

    if sender_domain and reply_domain:
        if sender_domain != reply_domain:
            findings.append({
                "level": "risk",
                "tag": "Incohérence",
                "text": (
                    f"Divergence From / Reply-To : « {sender_domain} » ≠ « {reply_domain} » "
                    "(signal classique de phishing ou d’usurpation)."
                ),
            })
        else:
            findings.append({
                "level": "ok",
                "tag": "Cohérence",
                "text": f"From et Reply-To pointent vers le même domaine (« {sender_domain} »).",
            })

    urls = _URL_RE.findall(f"{subject} {body}")
    if urls:
        ip_urls, short_urls, http_only = [], [], 0
        for raw in urls:
            parsed = urlparse(raw)
            host = (parsed.hostname or "").lower()
            if _IP_HOST_RE.match(host):
                ip_urls.append(host)
            if host in _SHORTENERS:
                short_urls.append(host)
            if parsed.scheme == "http":
                http_only += 1
        if ip_urls:
            findings.append({
                "level": "risk",
                "tag": "URL IP",
                "text": f"Lien pointant directement vers une adresse IP ({ip_urls[0]}) — très suspect.",
            })
        elif short_urls:
            findings.append({
                "level": "warn",
                "tag": "Lien raccourci",
                "text": f"Lien raccourci détecté ({short_urls[0]}) masquant la destination finale.",
            })
        elif http_only:
            findings.append({
                "level": "warn",
                "tag": "Lien HTTP",
                "text": f"{len(urls)} lien(s) détecté(s), dont {http_only} non chiffré(s) (HTTP).",
            })
        else:
            findings.append({
                "level": "ok",
                "tag": "Liens",
                "text": f"{len(urls)} lien(s) HTTPS détecté(s) dans le message.",
            })

    if _URGENCY_RE.search(f"{subject} {body}"):
        findings.append({
            "level": "warn",
            "tag": "Urgence",
            "text": "Formulations d’urgence ou d’incitation à l’action immédiate détectées.",
        })

    return findings


def parse_eml_upload(raw_bytes: bytes) -> dict:
    parser = BytesParser(policy=policy.default)
    try:
        message = parser.parsebytes(raw_bytes)
    except (MessageError, RecursionError, ValueError) as exc:
        raise ValueError("Fichier .eml illisible ou corrompu.") from exc

    raw_from = _normalize(str(message.get("From", "")))
    display_name, email_addr = parseaddr(raw_from)
    reply_to = _normalize(str(message.get("Reply-To", "")))
    subject = _normalize(str(message.get("Subject", "")))
    body, _ = _extract_body(message)
    return {
        "sender_name": display_name or (email_addr.split("@")[0] if "@" in email_addr else "Expéditeur .eml"),
        "sender": email_addr or raw_from,
        "reply_to": reply_to,
        "subject": subject,
        "body": body,
    }


def _read_secret(name: str, default: str | None = None) -> str | None:
    """Read configuration from environment, Streamlit Cloud secrets, or local .env.local."""
    env_val = os.getenv(name)
    if env_val and env_val.strip():
        return env_val.strip()
    try:
        secret_val = st.secrets.get(name)
        if secret_val and str(secret_val).strip():
            return str(secret_val).strip()
    except Exception:
        pass
    local_env = ROOT / ".env.local"
    if local_env.exists():
        val = dotenv_values(local_env).get(name)
        if val and val.strip():
            return val.strip()
    return default


def run_agent(subject: str, body: str, mode: str) -> dict:
    if mode == "openai":
        api_key = _read_secret("OPENAI_API_KEY")
        if not api_key:
            raise MissingOpenAIKey
        model = _read_secret("OPENAI_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL

    classifier = cached_classifier(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    if mode == "local":
        return triage_email(subject, body, classifier)

    with OpenAI(
        api_key=api_key,
        base_url="https://api.openai.com/v1",
        timeout=25.0,
        max_retries=0,
    ) as client:
        return triage_email(subject, body, classifier, client=client, model=model)


def analyze_item(item: dict, mode: str, store: TriageStore | None = None, persist: bool = True) -> str | None:
    try:
        started = perf_counter()
        result = run_agent(item["subject"], item["body"], mode)
        elapsed_ms = round((perf_counter() - started) * 1000)
    except MissingOpenAIKey:
        return "La clé OpenAI n’est pas configurée. Sélectionne le mode Local dans la barre latérale."
    except FileNotFoundError:
        return "Modèle introuvable. Lance « python src/trec07_train_app.py » pour le reconstruire."
    except (AuthenticationError, PermissionDeniedError):
        return "L’API OpenAI a refusé l’accès. Vérifie la clé du projet."
    except RateLimitError as error:
        quota = getattr(error, "code", None) in {"insufficient_quota", "credit_balance_exhausted"}
        if quota or "no credits remaining" in str(error).lower():
            return "Crédits OpenAI épuisés. Le mode Local reste disponible."
        return "Limite de requêtes OpenAI atteinte. Réessaie ou passe en mode Local."
    except APIConnectionError:
        return "Connexion à OpenAI impossible. Passe en mode Local."
    except (APIError, RuntimeError, ValueError, OSError, EOFError):
        return "L’analyse a échoué. Vérifie la configuration du modèle."

    item["result"] = result
    item["duration_ms"] = elapsed_ms
    item["effective_action"] = result["action"]
    item["metadata_findings"] = inspect_metadata(
        item.get("sender", ""), item.get("reply_to", ""), item["subject"], item["body"]
    )
    if persist and store is not None:
        try:
            item["analysis_id"] = store.record_analysis(result["action"], result["mode"], elapsed_ms)
        except sqlite3.Error:
            item["analysis_id"] = None
    return None


def apply_human_override(item: dict, new_action: str, store: TriageStore) -> tuple[bool, str]:
    if item["result"] is None:
        return False, "Lance d’abord l’analyse avant de corriger la décision."
    try:
        if item["analysis_id"] is None:
            item["analysis_id"] = store.record_analysis(
                item["result"]["action"], item["result"]["mode"], item["duration_ms"] or 0
            )
        changed = store.correct(item["analysis_id"], new_action)
    except (sqlite3.Error, LookupError):
        return False, "Impossible d’enregistrer la correction dans SQLite."
    item["effective_action"] = new_action
    if changed:
        return True, f"Déplacé vers « {ACTIONS[new_action]} » (enregistré dans SQLite)."
    return False, "Ce message est déjà dans ce dossier."


def _build_seed_inbox() -> list[dict]:
    items = []
    model_exists = MODEL_PATH.exists()
    for raw in SEED_MESSAGES:
        item = {
            **raw,
            "result": None,
            "duration_ms": None,
            "effective_action": None,
            "analysis_id": None,
            "metadata_findings": inspect_metadata(
                raw["sender"], raw["reply_to"], raw["subject"], raw["body"]
            ),
        }
        if raw["pre_triage"] and model_exists:
            analyze_item(item, "local", store=None, persist=False)
        items.append(item)
    return items


def init_state():
    if "active_view" not in st.session_state:
        st.session_state.active_view = "mail"
    if "active_folder" not in st.session_state:
        st.session_state.active_folder = "all"
    if "open_uid" not in st.session_state:
        st.session_state.open_uid = None
    if "engine_mode" not in st.session_state:
        st.session_state.engine_mode = "local"
    if "search_query" not in st.session_state:
        st.session_state.search_query = ""
    if "inbox_items" not in st.session_state:
        st.session_state.inbox_items = _build_seed_inbox()


def reset_demo_inbox():
    """Callback (runs before widgets render) to cleanly restore the 7 demo messages."""
    st.session_state.inbox_items = _build_seed_inbox()
    st.session_state.open_uid = None
    st.session_state.active_folder = "all"
    st.session_state.search_query = ""
    st.session_state._pending_toast = (
        "Exemples réinitialisés : 7 e-mails (3 pré-triés, 4 en attente).",
        ":material/restart_alt:",
    )


def triage_queue_callback(store: TriageStore):
    """Callback (runs before widgets render) to classify pending emails (or re-run all)."""
    items = st.session_state.inbox_items
    pending = [it for it in items if item_status(it) == "pending"]
    targets = pending if pending else items
    mode = st.session_state.engine_mode
    err_msg = None
    for it in targets:
        err_msg = analyze_item(it, mode, store=store, persist=True)
        if err_msg:
            break
    st.session_state.inbox_items = list(items)
    if err_msg:
        st.session_state._toolbar_error = err_msg
    else:
        action_txt = "trié(s)" if pending else "ré-analysé(s)"
        st.session_state._pending_toast = (
            f"{len(targets)} e-mail(s) {action_txt} en mode {MODES_SHORT[mode]} et enregistrés dans SQLite.",
            ":material/check_circle:",
        )


def item_status(item: dict) -> str:
    return item["effective_action"] or "pending"


def has_meta_risk(item: dict) -> bool:
    return any(f["level"] == "risk" for f in (item.get("metadata_findings") or []))


def french_percentage(value: float) -> str:
    return f"{value:.1%}".replace(".", ",").replace("%", " %")


def french_int(value: int) -> str:
    return f"{value:,}".replace(",", "\u202f")


def format_latency(ms: int | None) -> str:
    if ms is None:
        return "—"
    if ms >= 1000:
        return f"{ms / 1000:.2f} s".replace(".", ",")
    return f"{ms} ms"


def utc_dates(series):
    return pd.to_datetime(series, utc=True).dt.strftime("%d/%m/%Y %H:%M")


def _prefill_dialog(key: str):
    item = COMPOSE_PRESETS[key]
    st.session_state.dlg_sender = item["sender"]
    st.session_state.dlg_reply_to = item["reply_to"]
    st.session_state.dlg_subject = item["subject"]
    st.session_state.dlg_body = item["body"]


def _clear_dialog():
    for k in ("dlg_sender", "dlg_reply_to", "dlg_subject", "dlg_body"):
        st.session_state[k] = ""


@st.dialog("Nouveau message — Analyser & Trier", width="small")
def open_compose_dialog(store: TriageStore):
    mode = st.session_state.engine_mode
    st.caption(f"Moteur actif : **{MODES[mode]}**")

    p1, p2, p3, p4 = st.columns(4)
    p1.button("Légitime", icon=":material/check_circle:", on_click=_prefill_dialog, args=("legit",), width="stretch")
    p2.button("Ambigu", icon=":material/gpp_maybe:", on_click=_prefill_dialog, args=("review",), width="stretch")
    p3.button("Spam", icon=":material/report:", on_click=_prefill_dialog, args=("spam",), width="stretch")
    p4.button("Vider", icon=":material/delete_outline:", on_click=_clear_dialog, width="stretch")

    uploaded = st.file_uploader(
        "Ou importer un fichier e-mail brut (.eml)",
        type=["eml", "txt"],
        help="Extrait From, Reply-To, Objet et corps visible en mémoire locale.",
    )
    if uploaded is not None:
        token = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("_last_eml_token") != token:
            try:
                parsed = parse_eml_upload(uploaded.getvalue())
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state._last_eml_token = token
                st.session_state.dlg_sender = parsed["sender"]
                st.session_state.dlg_reply_to = parsed["reply_to"]
                st.session_state.dlg_subject = parsed["subject"]
                st.session_state.dlg_body = parsed["body"]
                st.rerun()

    with st.form("gmail_compose_form", border=False):
        c1, c2 = st.columns(2)
        sender = c1.text_input("Expéditeur (From — optionnel)", key="dlg_sender", placeholder="ex. alert@domaine.com")
        reply_to = c2.text_input("Répondre à (Reply-To — optionnel)", key="dlg_reply_to", placeholder="ex. support@domaine.com")
        subject = st.text_input("Objet", key="dlg_subject", placeholder="Objet du message")
        body = st.text_area("Message", key="dlg_body", placeholder="Saisis ou colle le contenu de l’e-mail…", height=180)
        submitted = st.form_submit_button(
            f"Analyser ({MODES_SHORT[mode]}) et ouvrir le verdict",
            icon=":material/bolt:",
            type="primary",
            width="stretch",
        )

    if submitted:
        subj_s, body_s = subject.strip(), body.strip()
        if not subj_s and not body_s:
            st.error("Saisis un objet ou le contenu de l’e-mail.")
            return
        sender_s = sender.strip()
        display = sender_s.split("@")[0] if "@" in sender_s else (sender_s or "Nouveau message")
        new_item = {
            "uid": f"msg{int(perf_counter() * 1000)}",
            "sender_name": display,
            "sender": sender_s,
            "reply_to": reply_to.strip(),
            "time": datetime.now(timezone.utc).strftime("%H:%M"),
            "subject": subj_s or "(Sans objet)",
            "body": body_s,
            "pre_triage": False,
            "result": None,
            "duration_ms": None,
            "effective_action": None,
            "analysis_id": None,
            "metadata_findings": [],
        }
        with st.spinner("Analyse en cours…"):
            err = analyze_item(new_item, mode, store=store, persist=True)
        if err:
            st.error(err)
            return
        st.session_state.inbox_items.insert(0, new_item)
        st.session_state.active_view = "mail"
        st.session_state.active_folder = "all"
        st.session_state.open_uid = new_item["uid"]
        st.rerun()


def render_sidebar(store: TriageStore):
    items = st.session_state.inbox_items
    stats = store.dashboard()
    counts = {
        "all": len(items),
        "boite_reception": sum(1 for it in items if item_status(it) == "boite_reception"),
        "a_verifier": sum(1 for it in items if item_status(it) == "a_verifier"),
        "spam": sum(1 for it in items if item_status(it) == "spam"),
        "pending": sum(1 for it in items if item_status(it) == "pending"),
    }

    with st.sidebar:
        st.html(
            f"""
            <div class="gm-brand">
                {_mi("mail", 22, "#0B57D0")}
                <span class="gm-logo-box"><span class="gm-logo-m">M</span></span>
                <span class="gm-brand-text">SmartMail</span>
            </div>
            """
        )

        # Iconic sky-blue Compose pill with Material edit icon
        if st.button("Nouveau message", icon=":material/edit:", key="gm_compose_btn"):
            open_compose_dialog(store)

        # Gmail Folder Navigation with Google Material icons
        folders = [
            ("all", ":material/inbox:", f"Boîte de réception ({counts['all']})"),
            ("boite_reception", ":material/check_circle:", f"Principale ({counts['boite_reception']})"),
            ("a_verifier", ":material/gpp_maybe:", f"À vérifier ({counts['a_verifier']})"),
            ("spam", ":material/report:", f"Spam ({counts['spam']})"),
            ("pending", ":material/schedule:", f"En attente ({counts['pending']})"),
        ]
        for fkey, ficon, flabel in folders:
            is_active = st.session_state.active_view == "mail" and st.session_state.active_folder == fkey
            if st.button(flabel, icon=ficon, key=f"gm_nav_{fkey}", type="primary" if is_active else "secondary"):
                st.session_state.active_view = "mail"
                st.session_state.active_folder = fkey
                st.session_state.open_uid = None
                st.rerun()

        st.html(f'<div class="gm-sb-heading"><span>Libellés &amp; Outils</span>{_mi("add", 16, "#5F6368")}</div>')
        tools = [
            ("analytics", ":material/bar_chart:", f"Tableau de bord ({stats['total']})"),
            ("architecture", ":material/hub:", "Architecture ML"),
        ]
        for vkey, vicon, vlabel in tools:
            is_active = st.session_state.active_view == vkey
            if st.button(vlabel, icon=vicon, key=f"gm_nav_{vkey}", type="primary" if is_active else "secondary"):
                st.session_state.active_view = vkey
                st.session_state.open_uid = None
                st.rerun()

        st.html('<div class="gm-sb-heading"><span>Moteur IA</span></div>')
        st.radio(
            "Moteur IA",
            ["local", "openai"],
            key="engine_mode",
            format_func=MODES.__getitem__,
            label_visibility="collapsed",
        )


def render_top_search_bar():
    c_search, c_right = st.columns([1.95, 1.25], vertical_alignment="center")
    with c_search:
        with st.container(key="gm_search_box"):
            st.text_input(
                "Rechercher",
                key="search_query",
                placeholder="Rechercher dans SmartMail (expéditeur, objet, mot-clé)…",
                label_visibility="collapsed",
            )
    with c_right:
        mode = st.session_state.engine_mode
        st.html(
            f"""
            <div class="gm-header-right">
                <span class="gm-engine-chip">{_mi("auto_awesome", 15, "#0B57D0")} {escape(MODES[mode])}</span>
                <span class="gm-engine-chip">{_mi("school", 15, "#5F6368")} FST · TREC 2007</span>
                <span class="gm-avatar-me" title="OUEDRAOGO Sayouba">SO</span>
            </div>
            """
        )


def render_inbox_list(store: TriageStore):
    items = st.session_state.inbox_items
    counts = {
        "all": len(items),
        "boite_reception": sum(1 for it in items if item_status(it) == "boite_reception"),
        "a_verifier": sum(1 for it in items if item_status(it) == "a_verifier"),
        "spam": sum(1 for it in items if item_status(it) == "spam"),
        "pending": sum(1 for it in items if item_status(it) == "pending"),
    }

    # Surface deferred feedback from toolbar callbacks
    pending_toast = st.session_state.pop("_pending_toast", None)
    if pending_toast:
        msg_txt, msg_ico = pending_toast
        st.toast(msg_txt, icon=msg_ico)
    toolbar_err = st.session_state.pop("_toolbar_error", None)
    if toolbar_err:
        st.error(toolbar_err)

    query = (st.session_state.get("search_query") or "").strip().lower()
    filtered = []
    for it in items:
        if st.session_state.active_folder != "all" and item_status(it) != st.session_state.active_folder:
            continue
        if query:
            hay = f"{it['sender_name']} {it['sender']} {it['subject']} {it['body']}".lower()
            if query not in hay:
                continue
        filtered.append(it)
    total_f = len(filtered)
    range_txt = f"1–{total_f} sur {len(items)}" if total_f else f"0 sur {len(items)}"

    # Gmail top toolbar: status chip on left, compact Material icon buttons grouped on the RIGHT
    with st.container(key="gm_toolbar"):
        col_status, col_spacer, b_triage, b_import, b_reset, b_ref, col_range = st.columns(
            [1.9, 3.3, 0.36, 0.36, 0.36, 0.36, 1.05], vertical_alignment="center"
        )
        if counts["pending"] > 0:
            col_status.html(
                f'<span class="gm-queue-chip gm-queue-pending">'
                f'{_mi("schedule", 15, "#1967D2")} {counts["pending"]} e-mail(s) en attente de tri</span>'
            )
        else:
            col_status.html(
                f'<span class="gm-queue-chip gm-queue-done">'
                f'{_mi("check_circle", 15, "#137333")} Tous les e-mails triés ({len(items)}/{len(items)})</span>'
            )

        triage_help = (
            f"Trier automatiquement les {counts['pending']} e-mail(s) en attente ({MODES_SHORT[st.session_state.engine_mode]})"
            if counts["pending"] > 0
            else f"Ré-analyser les {len(items)} e-mails ({MODES_SHORT[st.session_state.engine_mode]})"
        )
        b_triage.button(
            "",
            key="gm_tb_triage",
            icon=":material/bolt:",
            type="primary" if counts["pending"] > 0 else "secondary",
            help=triage_help,
            on_click=triage_queue_callback,
            args=(store,),
        )
        if b_import.button(
            "",
            key="gm_tb_import",
            icon=":material/upload_file:",
            help="Importer un fichier .eml ou analyser un nouvel e-mail",
        ):
            open_compose_dialog(store)
        b_reset.button(
            "",
            key="gm_tb_reset",
            icon=":material/restart_alt:",
            help="Réinitialiser les 7 exemples de démonstration",
            on_click=reset_demo_inbox,
        )
        if b_ref.button(
            "",
            key="gm_tb_refresh",
            icon=":material/refresh:",
            help="Actualiser l’affichage",
        ):
            st.rerun()

        col_range.html(
            f'<div class="gm-range-txt"><span>{range_txt}</span>'
            f'{_mi("chevron_left", 18, "#5F6368")}{_mi("chevron_right", 18, "#5F6368")}</div>'
        )

    # Gmail Category Tabs (Material icons only)
    with st.container(key="gm_cat_tabs"):
        ct1, ct2, ct3, ct4 = st.columns(4)
        cat_defs = [
            (ct1, "all", ":material/inbox:", f"Principale ({counts['all']})"),
            (ct2, "a_verifier", ":material/gpp_maybe:", f"À vérifier ({counts['a_verifier']})"),
            (ct3, "spam", ":material/report:", f"Spam ({counts['spam']})"),
            (ct4, "pending", ":material/schedule:", f"En attente ({counts['pending']})"),
        ]
        for col, fkey, fico, flbl in cat_defs:
            active = st.session_state.active_folder == fkey
            if col.button(flbl, icon=fico, key=f"gm_tab_{fkey}", type="primary" if active else "secondary", width="stretch"):
                st.session_state.active_folder = fkey
                st.rerun()

    if not filtered:
        st.html(
            """
            <div style="padding:3rem 1.5rem;text-align:center;color:#5F6368;">
                <div style="font-size:1rem;font-weight:600;color:#202124;">Aucun message dans cet onglet</div>
                <div style="font-size:0.86rem;margin-top:0.35rem;">Clique sur <strong>Trier la file</strong> pour classer les messages en attente ou sur <strong>Nouveau message</strong> pour analyser un e-mail.</div>
            </div>
            """
        )
        return

    badge_color = {
        "boite_reception": "green",
        "a_verifier": "orange",
        "spam": "red",
        "pending": "gray",
    }
    with st.container(key="gm_inbox_rows"):
        for it in filtered:
            st_code = item_status(it)
            pill = ACTION_PILL[st_code]
            bcol = badge_color[st_code]
            is_unread = st_code in ("pending", "a_verifier")
            star = ":material/star:" if st_code == "a_verifier" else ":material/star_border:"
            sender_disp = it["sender_name"]
            subj_disp = it["subject"]
            snippet = it["body"].replace("\n", " ")
            snippet = snippet[:72] + "…" if len(snippet) > 72 else snippet
            risk_chip = "  :red-badge[:material/warning: En-tête]" if has_meta_risk(it) else ""
            status_chip = f":{bcol}-badge[:material/{pill['ico']}: {pill['label']}]"

            if is_unread:
                row_md = (
                    f"{star}  **{sender_disp}**  ·  {status_chip}{risk_chip}  —  "
                    f"**{subj_disp}** — {snippet}  ·  **{it['time']}**"
                )
            else:
                row_md = (
                    f"{star}  {sender_disp}  ·  {status_chip}{risk_chip}  —  "
                    f"{subj_disp} — {snippet}  ·  {it['time']}"
                )

            if st.button(
                row_md,
                key=f"gm_row_{it['uid']}",
                type="primary" if is_unread else "secondary",
                width="stretch",
            ):
                st.session_state.open_uid = it["uid"]
                st.rerun()


def render_thread_view(store: TriageStore, item: dict):
    st_code = item_status(item)
    pill = ACTION_PILL[st_code]
    mode = st.session_state.engine_mode

    # Gmail Thread Top Action Bar (Material icons only)
    with st.container(key="gm_thread_toolbar"):
        b_back, b_inbox, b_rev, b_spam, b_run = st.columns([0.85, 1.3, 1.05, 0.95, 1.45])
        if b_back.button("Retour", icon=":material/arrow_back:", width="stretch"):
            st.session_state.open_uid = None
            st.rerun()
        if b_inbox.button("Boîte de réception", icon=":material/check_circle:", width="stretch"):
            ok_flag, msg = apply_human_override(item, "boite_reception", store)
            st.toast(msg, icon=":material/check_circle:" if ok_flag else ":material/info:")
            st.rerun()
        if b_rev.button("À vérifier", icon=":material/gpp_maybe:", width="stretch"):
            ok_flag, msg = apply_human_override(item, "a_verifier", store)
            st.toast(msg, icon=":material/check_circle:" if ok_flag else ":material/info:")
            st.rerun()
        if b_spam.button("Spam", icon=":material/report:", width="stretch"):
            ok_flag, msg = apply_human_override(item, "spam", store)
            st.toast(msg, icon=":material/check_circle:" if ok_flag else ":material/info:")
            st.rerun()
        run_lbl = (
            f"Analyser ({MODES_SHORT[mode]})"
            if item["result"] is None
            else f"Ré-analyser ({MODES_SHORT[mode]})"
        )
        run_ico = ":material/bolt:" if item["result"] is None else ":material/refresh:"
        if b_run.button(run_lbl, icon=run_ico, type="primary", width="stretch"):
            with st.spinner(f"Analyse en mode {MODES_SHORT[mode]}…"):
                err = analyze_item(item, mode, store=store, persist=True)
            if err:
                st.error(err)
            else:
                st.toast("Analyse enregistrée dans SQLite.", icon=":material/check_circle:")
                st.rerun()

    sender_dom = _extract_domain(item.get("sender", ""))
    reply_dom = _extract_domain(item.get("reply_to", ""))
    mismatch = bool(sender_dom and reply_dom and sender_dom != reply_dom)
    reply_line = ""
    if item.get("reply_to"):
        warn_html = (
            f'<span class="gm-warn-chip">{_mi("warning", 14, "#C5221F")} Domaine différent de From</span>'
            if mismatch else ""
        )
        reply_line = f' · Reply-To : {escape(item["reply_to"])}{warn_html}'

    avatar_bg = _avatar_color(item["sender_name"])
    st.html(
        f"""
        <div class="gm-thread-wrap">
            <div class="gm-thread-head">
                <h2 class="gm-thread-subject">{escape(item['subject'])}</h2>
                <span class="gm-label-pill" style="background:{pill['bg']};color:{pill['fg']};">
                    {_mi(pill['ico'], 15, pill['fg'])} {escape(pill['label'])}
                </span>
            </div>
            <div class="gm-sender-row">
                <div class="gm-sender-left">
                    <div class="gm-sender-avatar" style="background:{avatar_bg};">
                        {escape(_initials(item['sender_name'], item['sender']))}
                    </div>
                    <div>
                        <div>
                            <span class="gm-sender-name">{escape(item['sender_name'])}</span>
                            <span class="gm-sender-addr">&lt;{escape(item['sender'] or 'inconnu')}&gt;</span>
                        </div>
                        <div class="gm-sender-sub">à moi{reply_line}</div>
                    </div>
                </div>
                <div style="font-size:0.8rem;color:#5F6368;">{escape(item['time'])}</div>
            </div>
            <div class="gm-mail-body">{escape(item['body'])}</div>
        </div>
        """
    )

    result = item.get("result")
    findings = item.get("metadata_findings") or []

    if result is None:
        meta_html = _build_metadata_html(findings) if findings else ""
        st.html(
            f"""
            <div class="gm-ai-card">
                <div class="gm-ai-top">
                    <div class="gm-ai-title">{_mi("auto_awesome", 18, "#0B57D0")} Smart Email Filter — En attente d’analyse</div>
                    <span class="gm-label-pill" style="background:#F1F3F4;color:#5F6368;">Non classé</span>
                </div>
                <div style="font-size:0.88rem;color:#444746;">
                    Clique sur <strong>Analyser ({escape(MODES_SHORT[mode])})</strong> dans la barre d’action ci-dessus pour exécuter <code>TriageKNN</code> (Word2Vec 64D + mots-clés TF-IDF).
                </div>
                {meta_html}
            </div>
            """
        )
        return

    ev = result["classification"]
    ham_v = int(ev["ham_votes"])
    spam_v = int(ev["spam_votes"])
    cov_pct = max(0.0, min(1.0, float(ev["coverage"]))) * 100.0
    cov_col = "#188038" if cov_pct >= 25.0 else "#E37400"
    dist = ev.get("mean_distance")
    dist_str = f"{dist:.3f}".replace(".", ",") if dist is not None else "—"
    dots = (
        "".join('<span class="gm-dot" style="background:#188038;" title="Légitime"></span>' for _ in range(ham_v))
        + "".join('<span class="gm-dot" style="background:#D93025;" title="Spam"></span>' for _ in range(spam_v))
    ) or '<span style="font-size:0.74rem;color:#B06000;font-weight:600;">Vecteur nul (abstention)</span>'

    meta_parts = [MODES_SHORT[result["mode"]], format_latency(item.get("duration_ms"))]
    if item.get("analysis_id") is not None:
        meta_parts.insert(0, f"SQLite #{item['analysis_id']}")
    if item["effective_action"] != result["action"]:
        meta_parts.append(f"Corrigé · agent : {ACTIONS[result['action']]}")

    kw_html = ""
    if result["keywords"]:
        chips = "".join(f'<span class="gm-kw">{escape(kw)}</span>' for kw in result["keywords"])
        kw_html = f'<div class="gm-ai-sec">Mots-clés TF-IDF</div><div class="gm-kw-list">{chips}</div>'

    sum_html = ""
    if result["summary"]:
        sum_html = (
            f'<div class="gm-ai-sec">Résumé automatique</div>'
            f'<div class="gm-ai-text">{escape(result["summary"])}</div>'
        )

    meta_html = _build_metadata_html(findings) if findings else ""

    st.html(
        f"""
        <div class="gm-ai-card">
            <div class="gm-ai-top">
                <div class="gm-ai-title">
                    {_mi("auto_awesome", 18, "#0B57D0")} Analyse Smart Email Filter
                    <span class="gm-label-pill" style="background:{pill['bg']};color:{pill['fg']};">
                        {_mi(pill['ico'], 15, pill['fg'])} {escape(pill['label'])}
                    </span>
                </div>
                <div style="font-size:0.78rem;color:#5F6368;font-weight:500;display:flex;align-items:center;gap:0.35rem;">
                    {_mi("timer", 15, "#5F6368")} {escape(" · ".join(meta_parts))}
                </div>
            </div>
            <div class="gm-sig-row">
                <div class="gm-sig-box">
                    <div class="gm-sig-k">Votes KNN (k=5)</div>
                    <div class="gm-sig-v">{ham_v} ham · {spam_v} spam</div>
                    <div class="gm-dots">{dots}</div>
                </div>
                <div class="gm-sig-box">
                    <div class="gm-sig-k">Couverture vocab.</div>
                    <div class="gm-sig-v">{cov_pct:.0f} %</div>
                    <div class="gm-track"><div class="gm-fill" style="width:{cov_pct:.1f}%;background:{cov_col};"></div></div>
                    <div style="font-size:0.73rem;color:#5F6368;margin-top:0.25rem;">{int(ev['known_tokens'])}/{int(ev['total_tokens'])} mots reconnus (seuil 25 %)</div>
                </div>
                <div class="gm-sig-box">
                    <div class="gm-sig-k">Distance cosinus</div>
                    <div class="gm-sig-v">{escape(dist_str)}</div>
                    <div style="font-size:0.73rem;color:#5F6368;margin-top:0.25rem;">Moyenne sur les 5 plus proches voisins</div>
                </div>
            </div>
            <div class="gm-ai-sec">Justification</div>
            <div class="gm-ai-text">{escape(result['justification'])}</div>
            {kw_html}
            {sum_html}
            {meta_html}
        </div>
        """
    )


def _build_metadata_html(findings: list[dict]) -> str:
    tag_cls = {"ok": "gm-tag-ok", "warn": "gm-tag-warn", "risk": "gm-tag-risk"}
    rows = "".join(
        f'<li class="gm-meta-li">'
        f'<span class="gm-tag {tag_cls[f["level"]]}">{escape(f["tag"])}</span>'
        f'<span>{escape(f["text"])}</span>'
        f'</li>'
        for f in findings
    )
    return (
        '<div class="gm-ai-sec">Audit complémentaire des métadonnées &amp; liens (en mémoire)</div>'
        f'<ul class="gm-meta-ul">{rows}</ul>'
        '<div style="font-size:0.74rem;color:#5F6368;margin-top:0.4rem;">'
        'Le classifieur ML (TREC 2007) analyse uniquement l’objet et le corps ; ces indicateurs d’en-têtes '
        'complètent le contrôle humain sans être enregistrés en base SQLite.</div>'
    )


def render_analytics_view(store: TriageStore):
    stats = store.dashboard()
    recent = store.recent_analyses(limit=50)
    local_ms = [r["duration_ms"] for r in recent if r["mode"] == "local"]
    openai_ms = [r["duration_ms"] for r in recent if r["mode"] == "openai"]
    avg_local = f"{round(sum(local_ms) / len(local_ms))} ms" if local_ms else "—"
    avg_openai = f"{(sum(openai_ms) / len(openai_ms)) / 1000:.2f} s".replace(".", ",") if openai_ms else "—"

    st.html(
        f"""
        <div class="gm-page-pad">
            <h2 style="margin:0;font-size:1.35rem;font-weight:600;color:#1F1F1F;">Tableau de bord &amp; Audit SQLite</h2>
            <p style="margin:0.2rem 0 0;font-size:0.86rem;color:#5F6368;">
                Statistiques recalculées en direct après corrections humaines · Latence locale moy. <strong>{escape(avg_local)}</strong> · OpenAI moy. <strong>{escape(avg_openai)}</strong>
            </p>
        </div>
        """
    )

    spam_pct = french_percentage(stats["spam_rate"]) if stats["total"] else "—"
    review_pct = french_percentage(stats["review"] / stats["total"]) if stats["total"] else "—"
    st.html(
        f"""
        <div class="gm-page-pad" style="padding-top:0;">
            <div class="gm-kpi-grid">
                <div class="gm-kpi" style="border-top-color:#0B57D0;">
                    <div class="gm-kpi-k">E-mails analysés</div>
                    <div class="gm-kpi-v">{french_int(stats['total'])}</div>
                    <div class="gm-kpi-s">{french_int(stats['inbox'])} en boîte de réception</div>
                </div>
                <div class="gm-kpi" style="border-top-color:#D93025;">
                    <div class="gm-kpi-k">Taux de spam effectif</div>
                    <div class="gm-kpi-v">{escape(spam_pct)}</div>
                    <div class="gm-kpi-s">{french_int(stats['spam'])} spam(s) après correction</div>
                </div>
                <div class="gm-kpi" style="border-top-color:#E37400;">
                    <div class="gm-kpi-k">À vérifier</div>
                    <div class="gm-kpi-v">{french_int(stats['review'])}</div>
                    <div class="gm-kpi-s">{escape(review_pct)} en relecture humaine</div>
                </div>
                <div class="gm-kpi" style="border-top-color:#188038;">
                    <div class="gm-kpi-k">Corrections humaines</div>
                    <div class="gm-kpi-v">{french_int(stats['corrections'])}</div>
                    <div class="gm-kpi-s">{french_int(stats['corrected_analyses'])} analyse(s) modifiée(s)</div>
                </div>
            </div>
        </div>
        """
    )

    if stats["total"] == 0:
        st.info("Aucune analyse enregistrée dans SQLite. Lance un triage depuis la boîte de réception.")
        return

    c_left, c_right = st.columns([1, 1.35], gap="large")
    color_scale = alt.Scale(
        domain=["Boîte de réception", "À vérifier", "Spam"],
        range=["#188038", "#E37400", "#D93025"],
    )
    with c_left:
        st.markdown("##### Répartition des décisions")
        dist_df = pd.DataFrame([
            {"Décision": "Boîte de réception", "Nombre": stats["inbox"]},
            {"Décision": "À vérifier", "Nombre": stats["review"]},
            {"Décision": "Spam", "Nombre": stats["spam"]},
        ])
        dist_df = dist_df[dist_df["Nombre"] > 0]
        donut = (
            alt.Chart(dist_df)
            .mark_arc(innerRadius=54, outerRadius=90, cornerRadius=4)
            .encode(
                theta=alt.Theta("Nombre:Q"),
                color=alt.Color("Décision:N", scale=color_scale, legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["Décision:N", "Nombre:Q"],
            )
            .properties(height=240)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(donut, width="stretch")

    with c_right:
        st.markdown("##### Activité journalière (UTC)")
        daily = pd.DataFrame(stats["by_day"])
        if not daily.empty:
            melted = daily.melt(
                id_vars=["day"],
                value_vars=["inbox", "review", "spam"],
                var_name="Type",
                value_name="Messages",
            )
            melted["Type"] = melted["Type"].map({
                "inbox": "Boîte de réception",
                "review": "À vérifier",
                "spam": "Spam",
            })
            bar = (
                alt.Chart(melted)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34)
                .encode(
                    x=alt.X("day:N", title="Date (UTC)", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Messages:Q", title="Volume"),
                    color=alt.Color("Type:N", scale=color_scale, legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["day:N", "Type:N", "Messages:Q"],
                )
                .properties(height=240)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(bar, width="stretch")

    t_hist, t_corr = st.tabs(["Historique des analyses", "Journal des corrections"])
    with t_hist:
        analyses = store.recent_analyses(limit=25)
        df = pd.DataFrame(analyses)
        df["Date (UTC)"] = utc_dates(df["created_at"])
        df["Proposition"] = df["agent_action"].map(ACTIONS)
        df["Décision actuelle"] = df["effective_action"].map(ACTIONS)
        df["Mode"] = df["mode"].map(MODES_SHORT)
        df["Durée (ms)"] = df["duration_ms"]
        df = df.rename(columns={"id": "N°"})
        st.dataframe(
            df[["N°", "Date (UTC)", "Proposition", "Décision actuelle", "Mode", "Durée (ms)"]],
            hide_index=True,
            width="stretch",
        )
        options = [row["id"] for row in analyses]
        labels = {
            row["id"]: f"N° {row['id']} — {ACTIONS[row['effective_action']]} ({MODES_SHORT[row['mode']]})"
            for row in analyses
        }
        c_sel, c_act, c_btn = st.columns([1.4, 1.1, 0.8], vertical_alignment="bottom")
        chosen_id = c_sel.selectbox("Corriger une analyse", options, format_func=labels.__getitem__)
        current_row = store.get_analysis(int(chosen_id))
        new_act = c_act.selectbox(
            "Nouvelle décision",
            list(ACTIONS),
            index=list(ACTIONS).index(current_row["effective_action"]) if current_row else 0,
            format_func=ACTIONS.__getitem__,
        )
        if c_btn.button("Enregistrer", icon=":material/save:", type="primary", width="stretch"):
            try:
                changed = store.correct(int(chosen_id), new_act)
            except (sqlite3.Error, LookupError):
                st.error("Erreur lors de la correction.")
            else:
                if changed:
                    st.toast(f"Analyse #{chosen_id} → {ACTIONS[new_act]}", icon=":material/check_circle:")
                    st.rerun()
                else:
                    st.info("Décision déjà enregistrée.")

    with t_corr:
        corrections = store.recent_corrections(limit=25)
        if not corrections:
            st.info("Aucune correction enregistrée pour le moment.")
        else:
            cdf = pd.DataFrame(corrections)
            cdf["Date (UTC)"] = utc_dates(cdf["created_at"])
            cdf["Avant"] = cdf["from_action"].map(ACTIONS)
            cdf["Après"] = cdf["to_action"].map(ACTIONS)
            cdf = cdf.rename(columns={"analysis_id": "N° d’analyse"})
            st.dataframe(cdf[["N° d’analyse", "Date (UTC)", "Avant", "Après"]], hide_index=True, width="stretch")


def render_architecture_view():
    bench = load_benchmark_data()
    st.html(
        """
        <div class="gm-page-pad">
            <h2 style="margin:0;font-size:1.35rem;font-weight:600;color:#1F1F1F;">Architecture ML &amp; Benchmark TREC 2007</h2>
            <p style="margin:0.2rem 0 0;font-size:0.86rem;color:#5F6368;">
                Pipeline actif (TriageKNN · Word2Vec 64D + TF-IDF) comparé aux 10 modèles évalués sur 12 544 e-mails futurs.
            </p>
            <div class="gm-pipe-grid">
                <div class="gm-pipe">
                    <div class="gm-pipe-num">Étape 01 · Prétraitement</div>
                    <div class="gm-pipe-h">Chronologique &amp; SHA-256</div>
                    <div class="gm-pipe-p">
                        Objet + corps visible, normalisation NFKC, déduplication exacte et split 80/20 sans fuite
                        (48 516 train / 12 544 test inédits).
                    </div>
                </div>
                <div class="gm-pipe">
                    <div class="gm-pipe-num">Étape 02 · Modèle actif</div>
                    <div class="gm-pipe-h">TriageKNN (Word2Vec 64D)</div>
                    <div class="gm-pipe-p">
                        KNN (<em>k</em>=5, cosinus) sur embeddings CBOW 64D + outil local TF-IDF L2 (30 000 mots)
                        pour les 5 mots-clés explicatifs.
                    </div>
                </div>
                <div class="gm-pipe">
                    <div class="gm-pipe-num">Étape 03 · Triage sélectif</div>
                    <div class="gm-pipe-h">Dossier « À vérifier »</div>
                    <div class="gm-pipe-p">
                        Vecteur nul, &lt; 2 termes, couverture &lt; 25 % ou vote 3/2 → relecture humaine.
                        Intercepte <strong>42,3 %</strong> des erreurs (74,2 % avec LinearSVC à marge).
                    </div>
                </div>
            </div>
        </div>
        """
    )

    if bench and "supervised_holdout" in bench:
        rows = []
        for name, m in bench["supervised_holdout"].items():
            role = (
                "Champion benchmark"
                if name == "LinearSVC + TF-IDF"
                else ("Actif dans l’app" if name == "KNN + Word2Vec" else "Autre modèle")
            )
            rows.append({
                "Modèle": name,
                "Macro-F1 (%)": round(m["macro_f1"] * 100, 2),
                "FP": int(m["fp"]),
                "FN": int(m["fn"]),
                "Latence lot (ms)": round(m["predict_seconds"] * 1000, 1),
                "Statut": role,
            })
        bdf = pd.DataFrame(rows).sort_values("Macro-F1 (%)", ascending=False)
        bdf["Base"] = 92.0

        c1, c2 = st.columns([1.15, 1.05], gap="large")
        with c1:
            st.markdown("##### Benchmark supervisé — Macro-F1 (n = 12 544)")
            chart = (
                alt.Chart(bdf)
                .mark_bar(cornerRadiusEnd=5)
                .encode(
                    y=alt.Y(
                        "Modèle:N",
                        sort=alt.SortField(field="Macro-F1 (%)", order="descending"),
                        title=None,
                        axis=alt.Axis(labelLimit=190),
                    ),
                    x=alt.X("Base:Q", scale=alt.Scale(domain=[92, 100]), title="Macro-F1 (%)"),
                    x2=alt.X2("Macro-F1 (%):Q"),
                    color=alt.Color(
                        "Statut:N",
                        scale=alt.Scale(
                            domain=["Champion benchmark", "Actif dans l’app", "Autre modèle"],
                            range=["#0B57D0", "#E37400", "#BDC1C6"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Modèle", "Macro-F1 (%)", "FP", "FN", "Latence lot (ms)"],
                )
                .properties(height=360)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(chart, width="stretch")
        with c2:
            st.markdown("##### Détail des 10 modèles")
            st.dataframe(
                bdf[["Modèle", "Macro-F1 (%)", "FP", "FN", "Latence lot (ms)"]],
                hide_index=True,
                width="stretch",
                height=392,
            )


def main():
    st.set_page_config(
        page_title="SmartMail — Boîte de réception",
        page_icon=":material/mail:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.html(GMAIL_CSS)
    init_state()

    try:
        store = TriageStore(DB_PATH)
    except (sqlite3.Error, OSError):
        try:
            store = TriageStore(Path(tempfile.gettempdir()) / "smartmail_analytics.sqlite3")
        except (sqlite3.Error, OSError):
            st.error("Le stockage SQLite est indisponible.")
            st.stop()

    render_sidebar(store)
    render_top_search_bar()

    with st.container(key="gm_main_card"):
        view = st.session_state.active_view
        try:
            if view == "mail":
                open_uid = st.session_state.get("open_uid")
                if open_uid:
                    item = next(
                        (it for it in st.session_state.inbox_items if it["uid"] == open_uid),
                        None,
                    )
                    if item is not None:
                        render_thread_view(store, item)
                    else:
                        st.session_state.open_uid = None
                        render_inbox_list(store)
                else:
                    render_inbox_list(store)
            elif view == "analytics":
                render_analytics_view(store)
            else:
                render_architecture_view()
        except sqlite3.Error:
            st.error("La base SQLite est momentanément indisponible.")


if __name__ == "__main__":
    main()
