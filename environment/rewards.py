"""
Reward functions for the Customer Support Inbox environment.
Provides partial-progress signals at every step (not just episode end).
Reward is shaped so the agent gets meaningful gradient throughout the episode.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .models import (
    Action, ActionType, TicketState, TicketStatus,
    TicketCategory, TicketPriority, Reward, RewardBreakdown,
)


# ─── Step-level reward shaping ────────────────────────────────────────────────

def _step_penalty(turn_count: int, max_turns: int) -> float:
    """
    Small per-step penalty to discourage unnecessary actions.
    Penalty increases as turns accumulate.
    """
    if max_turns <= 1:
        return 0.0
    # Tiny linear penalty: 0.0 at turn 1, -0.05 at max_turns
    return -0.05 * (turn_count / max_turns)


def compute_step_reward(
    action: Action,
    prev_state: TicketState,
    new_state: TicketState,
    ticket_data: Dict[str, Any],
    episode_history: List[Dict[str, Any]],
    done: bool,
    final_score: Optional[float] = None,
) -> Reward:
    """
    Compute the reward for a single step.
    Provides partial signals throughout the episode.

    Reward components (all weighted, sum → score):
    - Classification accuracy bonus (immediate, one-time)
    - Response quality signal (immediate)
    - Progress milestones (classify → respond → resolve sequence)
    - SLA awareness bonus/penalty
    - Step efficiency penalty
    - Episode-end final grader score (only on done=True)
    """
    breakdown = RewardBreakdown()
    feedback_parts = []
    score = 0.0

    step_pen = _step_penalty(new_state.turn_count, new_state.max_turns)
    breakdown.step_penalty = round(step_pen, 3)

    # ── CLASSIFY action ────────────────────────────────────────────────────
    if action.action_type == ActionType.CLASSIFY:
        true_category = ticket_data.get("true_category")
        true_priority = ticket_data.get("true_priority")

        cat_match = 0.0
        pri_match = 0.0

        if action.category:
            if action.category.value == true_category:
                cat_match = 1.0
            elif action.category.value in _adjacent_categories(true_category):
                cat_match = 0.5

        if action.priority:
            if action.priority.value == true_priority:
                pri_match = 1.0
            elif action.priority.value in _adjacent_priorities(true_priority):
                pri_match = 0.5

        # Combined classification reward
        class_score = (cat_match * 0.6 + pri_match * 0.4)
        breakdown.classification_accuracy = round(class_score, 3)

        # Bonus for classifying first (good triage behavior)
        first_action = len(episode_history) <= 1
        if first_action:
            class_score = min(class_score * 1.1, 1.0)  # 10% bonus for triage-first
            feedback_parts.append("Bonus: Classified as first action (+10%).")

        score += class_score * 0.4  # Classification contributes 40% to step reward
        feedback_parts.append(f"Classification reward: cat={round(cat_match, 2)}, pri={round(pri_match, 2)}")

    # ── RESPOND / REQUEST_INFO action ──────────────────────────────────────
    elif action.action_type in (ActionType.RESPOND, ActionType.REQUEST_INFO):
        from .graders import _response_quality_score
        text = action.response_text or ""
        resp_quality = _response_quality_score(text, min_length=50)
        breakdown.response_quality = round(resp_quality, 3)
        score += resp_quality * 0.35  # Response contributes 35% to step reward
        feedback_parts.append(f"Response quality: {round(resp_quality, 2)}")

        # Bonus: responding to an angry customer (empathy rewarded more)
        from .graders import _contains_any, EMPATHY_PHRASES
        if ticket_data.get("customer", {}).get("sentiment") in ("angry", "negative"):
            if _contains_any(text, EMPATHY_PHRASES):
                score = min(score + 0.05, 1.0)
                feedback_parts.append("Bonus: Empathy for angry customer (+0.05).")

    # ── ESCALATE action ────────────────────────────────────────────────────
    elif action.action_type == ActionType.ESCALATE:
        needs_escalation = ticket_data.get("escalation_needed", False)
        correct_team = ticket_data.get("escalation_team")

        esc_score = 0.0
        if needs_escalation:
            esc_score = 0.6  # Correctly identified need to escalate
            if action.escalation_team and correct_team:
                if action.escalation_team == correct_team:
                    esc_score = 1.0
                    feedback_parts.append(f"✓ Escalated to correct team: {correct_team}")
                else:
                    esc_score = 0.7
                    feedback_parts.append(f"~ Wrong team (expected {correct_team}, got {action.escalation_team})")
            if action.escalation_reason and len(action.escalation_reason) > 20:
                esc_score = min(esc_score + 0.1, 1.0)
                feedback_parts.append("✓ Good escalation reason provided.")
        else:
            # Unnecessary escalation — penalize
            esc_score = 0.0
            score -= 0.1  # Penalty for unnecessary escalation
            feedback_parts.append("✗ Unnecessary escalation (ticket didn't require it).")

        breakdown.escalation_appropriateness = round(esc_score, 3)
        score += esc_score * 0.3

    # ── RESOLVE action ─────────────────────────────────────────────────────
    elif action.action_type == ActionType.RESOLVE:
        from .graders import _resolution_quality_score
        res_quality = _resolution_quality_score(
            action.resolution_notes or "",
            action.resolution_category,
            ticket_data.get("ideal_resolution", "fixed"),
            min_length=30,
        )
        breakdown.resolution_completeness = round(res_quality, 3)
        score += res_quality * 0.4
        feedback_parts.append(f"Resolution quality: {round(res_quality, 2)}")

        # Bonus: classified before resolving
        classified = any(e.get("action_type") == "classify" for e in episode_history)
        responded = any(e.get("action_type") in ("respond", "request_info") for e in episode_history)
        if classified and responded:
            score = min(score + 0.1, 1.0)
            feedback_parts.append("Bonus: Proper workflow (classify→respond→resolve) (+0.1).")
        elif classified:
            score = min(score + 0.05, 1.0)
            feedback_parts.append("Bonus: Classified before resolving (+0.05).")

    # ── TAG action ─────────────────────────────────────────────────────────
    elif action.action_type == ActionType.TAG:
        true_tags = set(ticket_data.get("true_tags", []))
        applied = set(action.tags or [])
        if true_tags and applied:
            overlap = true_tags & applied
            tag_score = min(len(overlap) / max(len(true_tags) * 0.5, 1), 1.0)
        elif applied:
            tag_score = 0.5  # Some tags, no ground truth
        else:
            tag_score = 0.0
        score += tag_score * 0.1  # Tags are minor
        feedback_parts.append(f"Tag score: {round(tag_score, 2)}")

    # ── Episode-end final score override ──────────────────────────────────
    if done and final_score is not None:
        # On done, the grader's final score dominates (weighted 70%)
        step_contribution = score * 0.3
        final_contribution = final_score * 0.7
        score = round(step_contribution + final_contribution + step_pen, 3)
        feedback_parts.append(f"Episode final grader score: {final_score}")
    else:
        score = round(max(0.0, min(1.0, score + step_pen)), 3)

    # ── SLA awareness ──────────────────────────────────────────────────────
    from datetime import datetime, timezone
    try:
        now = datetime.now(timezone.utc)
        deadline_str = new_state.sla_deadline
        if deadline_str:
            deadline = datetime.fromisoformat(deadline_str)
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            time_left = (deadline - now).total_seconds()
            sla_pct = time_left / (ticket_data.get("sla_hours", 24) * 3600)

            if sla_pct < 0 and not done:
                # SLA breached mid-episode
                score = max(0.0, score - 0.1)
                breakdown.sla_compliance = 0.0
                feedback_parts.append("⚠ SLA breached!")
            elif sla_pct > 0.5:
                breakdown.sla_compliance = 1.0
            else:
                breakdown.sla_compliance = round(max(0.0, sla_pct * 2), 3)
    except Exception:
        breakdown.sla_compliance = 0.5

    score = round(max(0.0, min(1.0, score)), 3)

    # ── Cumulative score (simple approximation) ────────────────────────────
    prev_steps_count = max(len(episode_history) - 1, 0)
    cumulative = round(
        (score + prev_steps_count * 0.5) / max(prev_steps_count + 1, 1),
        3
    )

    feedback = "; ".join(feedback_parts) if feedback_parts else "Step processed."

    return Reward(
        score=score,
        cumulative_score=cumulative,
        done=done,
        breakdown=breakdown,
        feedback=feedback,
        task_complete=done and (final_score or 0.0) >= 0.5,
    )


def _adjacent_priorities(priority: str) -> List[str]:
    mapping = {
        "low": ["medium"],
        "medium": ["low", "high"],
        "high": ["medium", "urgent"],
        "urgent": ["high"],
    }
    return mapping.get(priority, [])


def _adjacent_categories(category: str) -> List[str]:
    mapping = {
        "billing": ["account"],
        "account": ["billing", "technical"],
        "technical": ["account"],
        "shipping": ["returns"],
        "returns": ["shipping"],
        "complaint": ["general"],
        "general": ["complaint"],
    }
    return mapping.get(category, [])
