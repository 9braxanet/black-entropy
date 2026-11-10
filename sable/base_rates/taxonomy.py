"""
sable/base_rates/taxonomy.py
Keyword-based event type classifier.
Maps free-text question descriptions to the 8 canonical event types.
"""
from __future__ import annotations
import re
from enum import Enum


class EventType(str, Enum):
    FED_RATE_DECISION           = "fed_rate_decision"
    ECONOMIC_INDICATOR_SURPRISE = "economic_indicator_surprise"
    GEOPOLITICAL_ESCALATION     = "geopolitical_escalation"
    CORPORATE_EARNINGS_SURPRISE = "corporate_earnings_surprise"
    REGULATORY_ACTION           = "regulatory_action"
    ELECTION_OUTCOME            = "election_outcome"
    CENTRAL_BANK_COMMUNICATION  = "central_bank_communication"
    MACRO_REGIME_SHIFT          = "macro_regime_shift"
    UNKNOWN                     = "unknown"


# Order matters: more specific patterns first
_RULES: list[tuple[list[str], EventType]] = [
    # Fed / central bank rate decisions
    (["fed rate", "cut rates", "fomc", "federal funds rate", "rate cut", "rate hike", "fed cuts", "fed hikes",
      "basis points", "25bp", "50bp", "boe rate", "ecb rate", "rba rate"],
     EventType.FED_RATE_DECISION),

    # Central bank communication (broader than rate decision)
    (["fed chair", "powell", "lagarde", "bailey", "central bank statement",
      "monetary policy statement", "fed minutes", "dot plot"],
     EventType.CENTRAL_BANK_COMMUNICATION),

    # Elections
    (["election", "presidential", "senate", "congress", "parliament",
      "referendum", "ballot", "vote", "polling", "candidate", "democrat", "republican"],
     EventType.ELECTION_OUTCOME),

    # Geopolitical
    (["war", "invasion", "invade", "military", "sanctions", "conflict", "nato",
      "ceasefire", "missile", "troops", "escalat", "nuclear", "taiwan", "ukraine"],
     EventType.GEOPOLITICAL_ESCALATION),

    # Regulatory
    (["sec", "ftc", "antitrust", "finma", "fca", "regulation", "enforcement",
      "fine", "lawsuit", "lawsuit", "court ruling", "legislation", "ban"],
     EventType.REGULATORY_ACTION),

    # Corporate earnings
    (["earnings", "revenue", "eps", "quarterly results", "guidance",
      "beats estimates", "misses estimates", "profit warning"],
     EventType.CORPORATE_EARNINGS_SURPRISE),

    # Macro indicators
    (["cpi", "inflation", "gdp", "unemployment", "nfp", "jobs report",
      "pce", "ppi", "retail sales", "ism", "pmi", "housing starts", "industrial"],
     EventType.ECONOMIC_INDICATOR_SURPRISE),

    # Macro regime
    (["recession", "soft landing", "stagflation", "bear market", "bull market",
      "credit crisis", "financial crisis", "yield curve", "inversion",
      "default", "sovereign debt"],
     EventType.MACRO_REGIME_SHIFT),
]


def classify(text: str) -> EventType:
    """
    Classify a question or event description into an EventType.
    Case-insensitive keyword matching, first match wins.
    Returns EventType.UNKNOWN if no rule matches.
    """
    lower = text.lower()

    for keywords, event_type in _RULES:
        if any(kw in lower for kw in keywords):
            return event_type

    return EventType.UNKNOWN


def classify_batch(texts: list[str]) -> list[EventType]:
    return [classify(t) for t in texts]


def event_type_from_str(s: str) -> EventType:
    """Safe conversion from string, falls back to UNKNOWN."""
    try:
        return EventType(s)
    except ValueError:
        return EventType.UNKNOWN
