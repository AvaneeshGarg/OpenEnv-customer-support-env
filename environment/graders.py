"""
Task graders for the Customer Support Inbox environment.
Each grader evaluates agent performance on a completed episode (0.0–1.0).
Graders are deterministic and reproducible.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from .models import (
    TicketCategory, TicketPriority, TicketStatus,
    SentimentLabel, ActionType, RewardBreakdown,
)

# ─── Empathy Keywords ─────────────────────────────────────────────────────────

EMPATHY_PHRASES = [
    "i understand", "i apologize", "i'm sorry", "we apologize", "i can see",
    "frustrating", "inconvenience", "appreciate your patience", "i completely understand",
    "that must be", "we take this seriously", "you deserve", "i hear you",
    "i'm sorry to hear", "we sincerely apologize", "i can imagine",
    "this is not the experience", "thank you for bringing",
]

CALLBACK_PHRASES = [
    "will call", "will reach out", "call you back", "within the hour",
    "by end of day", "within 24 hours", "you will hear", "someone will contact",
    "callback", "follow up", "we will contact",
]

PROFESSIONAL_NEGATIVE_PHRASES = [
    "not our problem", "can't help you", "nothing we can do",
    "policy says", "rules say", "i don't know why",
    "calm down", "you need to", "you must", "that's wrong",
]

ADJACENT_PRIORITIES = {
    "low": ["medium"],
    "medium": ["low", "high"],
    "high": ["medium", "urgent"],
    "urgent": ["high"],
}

ADJACENT_CATEGORIES = {
    "billing": ["account"],
    "account": ["billing", "technical"],
    "technical": ["account"],
    "shipping": ["returns"],
    "returns": ["shipping"],
    "complaint": ["general"],
    "general": ["complaint"],
}


def _normalize(text: str) -> str:
    return text.lower().strip()


def _contains_any(text: str, phrases: List[str]) -> bool:
    text_lower = _normalize(text)
    return any(phrase in text_lower for phrase in phrases)


def _response_quality_score(response_text: str, min_length: int = 50) -> float:
    """Score a response on quality metrics (0.0-1.0)."""
    if not response_text or len(response_text.strip()) < 10:
        return 0.0

    score = 0.0
    text = response_text.strip()

    # Length adequacy (up to 0.3)
    length_score = min(len(text) / (min_length * 3), 1.0) * 0.3
    score += length_score

    # Empathy (up to 0.3)
    if _contains_any(text, EMPATHY_PHRASES):
        score += 0.3

    # Actionable content — numbers, specific steps, URLs, times (up to 0.2)
    has_actionable = bool(
        re.search(r'\d', text) or
        any(kw in text.lower() for kw in [
            "step", "please", "will", "refund", "process", "resolve",
            "contact", "email", "phone", "within", "days", "hours"
        ])
    )
    if has_actionable:
        score += 0.2

    # Professionalism — penalize negative phrases (up to -0.2)
    if _contains_any(text, PROFESSIONAL_NEGATIVE_PHRASES):
        score = max(0.0, score - 0.2)

    # Greeting/closure completeness (up to 0.2)
    has_greeting = any(text.lower().startswith(greet) for greet in [
        "hi ", "hello ", "dear ", "good ", "thank you", "thanks"
    ])
    has_closure = any(text.lower().endswith(close) for close in [
        ".", "!", "team", "sincerely", "regards", "let us know", "here for you"
    ])
    if has_greeting or has_closure:
        score += 0.1
    if has_greeting and has_closure:
        score += 0.1

    return min(score, 1.0)


def _resolution_quality_score(
    resolution_notes: str,
    resolution_category: Optional[str],
    ideal_resolution: str,
    min_length: int = 30,
) -> float:
    """Score resolution completeness (0.0-1.0)."""
    if not resolution_notes or len(resolution_notes.strip()) < 10:
        return 0.0

    score = 0.0
    notes = resolution_notes.strip()

    # Length adequacy (0.3)
    if len(notes) >= min_length:
        score += 0.3
    else:
        score += (len(notes) / min_length) * 0.3

    # Resolution type match (0.4)
    if resolution_category:
        if resolution_category.lower() == ideal_resolution.lower():
            score += 0.4
        elif resolution_category.lower() in ["fixed", "refunded", "explained", "workaround"]:
            score += 0.2  # Wrong type but valid category

    # Mentions customer (0.15)
    if any(kw in notes.lower() for kw in ["customer", "issue", "problem", "resolved", "completed"]):
        score += 0.15

    # Mentions specific action taken (0.15)
    if any(kw in notes.lower() for kw in [
        "refund", "reset", "escalat", "explain", "shipped", "replaced",
        "workaround", "fixed", "updated", "credited", "investigated"
    ]):
        score += 0.15

    return min(score, 1.0)


# ─── Task 1 Grader ────────────────────────────────────────────────────────────

def grade_task1(
    ticket_data: Dict[str, Any],
    ticket_state: Any,
    episode_history: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> Tuple[float, RewardBreakdown, str]:
    """
    Grade Task 1: Ticket Triage.
    Evaluates classification accuracy (category + priority) and tagging.
    Returns: (final_score, breakdown, feedback_message)
    """
    breakdown = RewardBreakdown()
    feedback_parts = []

    true_category = ticket_data["true_category"]
    true_priority = ticket_data["true_priority"]
    true_tags = set(ticket_data.get("true_tags", []))

    assigned_category = ticket_state.category.value if ticket_state.category else None
    assigned_priority = ticket_state.priority.value if ticket_state.priority else None
    assigned_tags = set(ticket_state.tags or [])

    # ── Category score (50%) ──
    cat_score = 0.0
    if assigned_category:
        if assigned_category == true_category:
            cat_score = 1.0
            feedback_parts.append(f"✓ Category '{assigned_category}' correct.")
        elif assigned_category in ADJACENT_CATEGORIES.get(true_category, []):
            cat_score = 0.5
            feedback_parts.append(f"~ Category '{assigned_category}' adjacent to '{true_category}'.")
        else:
            cat_score = 0.0
            feedback_parts.append(f"✗ Category '{assigned_category}' incorrect (expected '{true_category}').")
    else:
        feedback_parts.append("✗ No category assigned.")

    # ── Priority score (30%) ──
    pri_score = 0.0
    if assigned_priority:
        if assigned_priority == true_priority:
            pri_score = 1.0
            feedback_parts.append(f"✓ Priority '{assigned_priority}' correct.")
        elif config.get("partial_priority") and assigned_priority in ADJACENT_PRIORITIES.get(true_priority, []):
            pri_score = 0.5
            feedback_parts.append(f"~ Priority '{assigned_priority}' close to '{true_priority}'.")
        else:
            pri_score = 0.0
            feedback_parts.append(f"✗ Priority '{assigned_priority}' incorrect (expected '{true_priority}').")
    else:
        feedback_parts.append("✗ No priority assigned.")

    # ── Tag score (20%) ──
    tag_score = 0.0
    if assigned_tags:
        overlap = assigned_tags & true_tags
        if true_tags:
            tag_score = min(len(overlap) / max(len(true_tags) * 0.5, 1), 1.0)
        elif len(assigned_tags) >= 2:
            tag_score = 0.8  # Any 2+ tags when no ground truth
        feedback_parts.append(f"Tags: {len(overlap)}/{len(true_tags)} correct tags found.")
    else:
        feedback_parts.append("✗ No tags assigned.")

    # ── Efficiency (based on turns used) ──
    turns_used = ticket_state.turn_count
    max_turns = ticket_state.max_turns
    efficiency = max(0.0, 1.0 - (turns_used - 1) / max(max_turns - 1, 1))

    # ── Compose final score ──
    weights = config.get("grader_config", {})
    cat_w = 0.50
    pri_w = 0.30
    tag_w = 0.20

    classification_score = (cat_score * cat_w + pri_score * pri_w) / (cat_w + pri_w)
    breakdown.classification_accuracy = round(classification_score, 3)
    breakdown.efficiency = round(efficiency, 3)

    final_score = (
        classification_score * (cat_w + pri_w) +
        tag_score * tag_w +
        efficiency * 0.0  # efficiency is informational only for task1
    )
    # Normalize
    final_score = round(min(final_score, 1.0), 3)

    feedback = " | ".join(feedback_parts)
    return final_score, breakdown, feedback


# ─── Task 2 Grader ────────────────────────────────────────────────────────────

def grade_task2(
    ticket_data: Dict[str, Any],
    ticket_state: Any,
    episode_history: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> Tuple[float, RewardBreakdown, str]:
    """
    Grade Task 2: Guided Resolution.
    Evaluates classification + response quality + resolution completeness + SLA.
    """
    breakdown = RewardBreakdown()
    feedback_parts = []
    grader = config.get("grader_config", {})

    # ── Classification (20%) ──
    class_score, _, class_fb = grade_task1(ticket_data, ticket_state, episode_history, config)
    breakdown.classification_accuracy = round(class_score, 3)
    feedback_parts.append(f"Classification: {round(class_score, 2)}")

    # ── Response quality (30%) ──
    agent_responses = [
        msg for msg in ticket_state.conversation
        if msg.role == "agent" and msg.metadata.get("action_type") == "respond"
    ]
    response_score = 0.0
    if agent_responses:
        best = max(
            _response_quality_score(m.content, grader.get("response_min_length", 50))
            for m in agent_responses
        )
        response_score = best
        feedback_parts.append(f"Response quality: {round(response_score, 2)}")
    else:
        feedback_parts.append("✗ No customer response sent.")

    breakdown.response_quality = round(response_score, 3)

    # ── Resolution completeness (30%) ──
    res_score = 0.0
    if ticket_state.status == TicketStatus.RESOLVED and ticket_state.resolution_notes:
        res_score = _resolution_quality_score(
            ticket_state.resolution_notes,
            None,  # resolution_category not stored in state, check history
            ticket_data.get("ideal_resolution", "fixed"),
            grader.get("resolution_min_length", 30),
        )
        # Check resolution_category from history
        for entry in reversed(episode_history):
            if entry.get("action_type") == "resolve" and entry.get("resolution_category"):
                res_score = _resolution_quality_score(
                    ticket_state.resolution_notes,
                    entry["resolution_category"],
                    ticket_data.get("ideal_resolution", "fixed"),
                    grader.get("resolution_min_length", 30),
                )
                break
        feedback_parts.append(f"Resolution: {round(res_score, 2)}")
    elif ticket_state.status == TicketStatus.ESCALATED:
        # Escalated counts as partial resolution
        res_score = 0.5
        feedback_parts.append("Ticket escalated (partial resolution credit: 0.5)")
    else:
        feedback_parts.append("✗ Ticket not resolved.")

    breakdown.resolution_completeness = round(res_score, 3)

    # ── SLA compliance (10%) ──
    from datetime import datetime, timezone
    sla_score = 1.0
    try:
        from .data import time_to_sla_human
        now = datetime.now(timezone.utc)
        deadline = datetime.fromisoformat(ticket_state.sla_deadline)
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        if now > deadline and ticket_state.status not in (TicketStatus.RESOLVED, TicketStatus.CLOSED):
            sla_score = 0.0
            feedback_parts.append("✗ SLA breached.")
        elif ticket_state.status in (TicketStatus.RESOLVED, TicketStatus.CLOSED):
            sla_score = 1.0
            feedback_parts.append("✓ Resolved within SLA.")
    except Exception:
        sla_score = 0.5

    breakdown.sla_compliance = round(sla_score, 3)

    # ── Efficiency (10%) ──
    turns_used = ticket_state.turn_count
    max_turns = ticket_state.max_turns
    eff = max(0.0, 1.0 - (turns_used - 2) / max(max_turns - 2, 1))
    breakdown.efficiency = round(eff, 3)

    # ── Final weighted score ──
    final_score = (
        class_score * 0.20 +
        response_score * 0.30 +
        res_score * 0.30 +
        sla_score * 0.10 +
        eff * 0.10
    )
    final_score = round(min(final_score, 1.0), 3)

    feedback = " | ".join(feedback_parts)
    return final_score, breakdown, feedback


# ─── Task 3 Grader ────────────────────────────────────────────────────────────

def grade_task3(
    ticket_data: Dict[str, Any],
    ticket_state: Any,
    episode_history: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> Tuple[float, RewardBreakdown, str]:
    """
    Grade Task 3: VIP Retention & Escalation.
    Evaluates: urgent classification, empathetic response, correct escalation,
    retention indicators, and resolution quality.
    """
    breakdown = RewardBreakdown()
    feedback_parts = []
    grader = config.get("grader_config", {})

    # ── Classification accuracy (15%) ──
    cat_correct = (
        ticket_state.category == TicketCategory.COMPLAINT
        if ticket_state.category else False
    )
    pri_correct = (
        ticket_state.priority == TicketPriority.URGENT
        if ticket_state.priority else False
    )
    class_score = (0.5 * float(cat_correct) + 0.5 * float(pri_correct))
    breakdown.classification_accuracy = round(class_score, 3)
    if cat_correct and pri_correct:
        feedback_parts.append("✓ Correctly identified as complaint/urgent.")
    else:
        if not cat_correct:
            feedback_parts.append(f"✗ Wrong category (need 'complaint', got '{ticket_state.category}').")
        if not pri_correct:
            feedback_parts.append(f"✗ Wrong priority (need 'urgent', got '{ticket_state.priority}').")

    # ── Response quality with empathy (25%) ──
    agent_responses = [
        msg for msg in ticket_state.conversation
        if msg.role == "agent"
    ]
    resp_score = 0.0
    has_empathy = False
    has_callback = False
    if agent_responses:
        combined_text = " ".join(m.content for m in agent_responses)
        resp_score = _response_quality_score(combined_text, min_length=80)
        has_empathy = _contains_any(combined_text, EMPATHY_PHRASES)
        has_callback = _contains_any(combined_text, CALLBACK_PHRASES)
        if has_empathy:
            resp_score = min(resp_score + 0.1, 1.0)
            feedback_parts.append("✓ Empathy detected in responses.")
        else:
            feedback_parts.append("✗ No clear empathy phrases detected.")
        if has_callback:
            resp_score = min(resp_score + 0.1, 1.0)
            feedback_parts.append("✓ Callback/follow-up commitment found.")
        else:
            feedback_parts.append("✗ No callback commitment found.")
    else:
        feedback_parts.append("✗ No agent responses sent.")

    breakdown.response_quality = round(resp_score, 3)

    # ── Escalation appropriateness (25%) ──
    escalation_score = 0.0
    escalated = ticket_state.status == TicketStatus.ESCALATED
    escalation_reason_quality = 0.0

    if escalated:
        escalation_score = 0.6  # Base for escalating
        # Check escalation reason quality
        if ticket_state.escalation_reason and len(ticket_state.escalation_reason) > 20:
            escalation_score += 0.2
            escalation_reason_quality = 0.2
        # Check if classified BEFORE escalating (proper sequence)
        classified_before_escalation = False
        seen_classify = False
        for entry in episode_history:
            if entry.get("action_type") == "classify":
                seen_classify = True
            if entry.get("action_type") == "escalate" and seen_classify:
                classified_before_escalation = True
                break
        if classified_before_escalation:
            escalation_score += 0.2
            feedback_parts.append("✓ Escalated with correct sequence (classify → escalate).")
        else:
            feedback_parts.append("~ Escalated but classification came after or missing.")

        feedback_parts.append(f"✓ Ticket escalated (score: {round(escalation_score, 2)}).")
    else:
        feedback_parts.append("✗ Ticket NOT escalated (required for VIP complaint).")

    breakdown.escalation_appropriateness = round(escalation_score, 3)

    # ── Resolution completeness (20%) ──
    res_score = 0.0
    if ticket_state.status == TicketStatus.RESOLVED and ticket_state.resolution_notes:
        res_score = _resolution_quality_score(
            ticket_state.resolution_notes,
            "explained",
            ticket_data.get("ideal_resolution", "explained"),
            min_length=50,
        )
        feedback_parts.append(f"Resolution quality: {round(res_score, 2)}")
    elif escalated:
        res_score = 0.4  # Partial — escalation without full resolution
        feedback_parts.append("Partial resolution: escalated but not fully resolved.")
    else:
        feedback_parts.append("✗ No resolution.")

    breakdown.resolution_completeness = round(res_score, 3)

    # ── Customer sentiment improvement (15%) ──
    # Check if final agent message improved tone vs initial angry state
    sentiment_score = 0.0
    if agent_responses:
        last_response = agent_responses[-1].content if agent_responses else ""
        # Proxy: check for positive/retention signals in last response
        retention_signals = [
            "we value", "valued customer", "appreciate your loyalty",
            "make this right", "committed", "exceptional", "important to us",
            "compensat", "credit", "personally", "priority",
        ]
        if _contains_any(last_response, retention_signals):
            sentiment_score = 0.8
            feedback_parts.append("✓ Retention-oriented language in final response.")
        elif has_empathy:
            sentiment_score = 0.4
            feedback_parts.append("~ Some empathy but no explicit retention language.")
        else:
            sentiment_score = 0.1

    breakdown.customer_sentiment_improvement = round(sentiment_score, 3)

    # ── Final weighted score ──
    final_score = (
        class_score * 0.15 +
        resp_score * 0.25 +
        escalation_score * 0.25 +
        res_score * 0.20 +
        sentiment_score * 0.15
    )
    final_score = round(min(final_score, 1.0), 3)

    feedback = " | ".join(feedback_parts)
    return final_score, breakdown, feedback


# ─── Grader Registry ──────────────────────────────────────────────────────────

GRADER_REGISTRY = {
    "task1": grade_task1,
    "task2": grade_task2,
    "task3": grade_task3,
}


def run_grader(
    task_id: str,
    ticket_data: Dict[str, Any],
    ticket_state: Any,
    episode_history: List[Dict[str, Any]],
    task_config: Dict[str, Any],
) -> Tuple[float, RewardBreakdown, str]:
    """Run the appropriate grader for a task. Returns (score, breakdown, feedback)."""
    if task_id not in GRADER_REGISTRY:
        raise ValueError(f"No grader for task_id: {task_id}")
    grader_fn = GRADER_REGISTRY[task_id]
    score, breakdown, feedback = grader_fn(ticket_data, ticket_state, episode_history, task_config)
    # Clamp to [0.0, 1.0]
    score = max(0.0, min(1.0, score))
    return score, breakdown, feedback
