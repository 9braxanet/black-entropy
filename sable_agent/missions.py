"""
sable_agent/missions.py
Mission registry. A mission is a narrow objective with an enforced
output schema and a fixed gate. The objective template is filled by the
HARNESS — nothing the model reads can change what it was asked to do.

Output schemas are minimal validators: {field: type} with '?' prefix
for optional. Citation rules are enforced by the runtime, not here.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Budget:
    max_steps:    int   = 12
    max_fetches:  int   = 20
    wall_clock_s: float = 300.0


@dataclass
class Mission:
    name:             str
    objective:        str                 # template with {placeholders}
    allowed_tools:    list[str]
    output_schema:    dict                # field → python type name
    gate:             str                 # gates.py routing key
    min_citations:    int   = 0           # distinct-domain citations required
    domain_allowlist: Optional[list[str]] = None   # None = any domain
    budget:           Budget = field(default_factory=Budget)


MISSIONS: dict[str, Mission] = {

    "resolve_research": Mission(
        name          = "resolve_research",
        objective     = (
            "Determine whether this forecast question has objectively resolved, "
            "and if so how. Question: {question!r} (contract {contract_id}). "
            "proposed_outcome must be exactly 'YES', 'NO', or 'UNRESOLVED'. "
            "Use search_web to find real source URLs — never guess a URL. "
            "Cite at least two INDEPENDENT sources (different domains) whose "
            "fetched text actually supports the outcome. If the outcome is not "
            "yet determinable, 'UNRESOLVED' is a valid, honest answer."
        ),
        allowed_tools = ["search_web", "fetch_url", "search_markets"],
        output_schema = {
            "proposed_outcome": "enum:YES|NO|UNRESOLVED",
            "confidence":       "float",
            "reasoning":        "str",
        },
        gate          = "resolutions_queue",
        min_citations = 2,
    ),

    "market_scout": Mission(
        name          = "market_scout",
        objective     = (
            "Find open Manifold markets that match this internal forecast "
            "question: {question!r} (event type {event_type}). A match must be "
            "the SAME underlying event and resolution horizon, not merely the "
            "same topic. Return up to 3 candidates ranked by fit; an empty "
            "candidate list is a valid answer."
        ),
        allowed_tools = ["search_markets"],
        output_schema = {
            "candidates": "list",          # [{contract_id, question, probability, fit_rationale}]
            "reasoning":  "str",
        },
        gate          = "matches_queue",
    ),

    "question_draft": Mission(
        name          = "question_draft",
        objective     = (
            "Draft {n} forecastable binary questions for the maritime/supply-"
            "chain vertical, horizon 3-14 days, theme: {theme!r}. Each needs "
            "unambiguous resolution criteria and a resolution source that is "
            "INDEPENDENT of the signals used to forecast it (state both)."
        ),
        allowed_tools = ["read_calibration"],
        output_schema = {
            "questions": "list",           # [{question, event_type, horizon_days,
            "reasoning": "str",            #   resolution_criteria, resolution_source}]
        },
        gate          = "questions_queue",
    ),
}
