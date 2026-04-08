---
title: OpenEnv Customer Support Env
colorFrom: pink
colorTo: indigo
sdk: docker
pinned: false
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
title: Customer Support Inbox OpenEnv
emoji: 🎧
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
license: apache-2.0
tags:

- openenv
- customer-support
- NLP
- multi-turn
- real-world

---

# Customer Support Inbox — OpenEnv

[![OpenEnv Spec](https://img.shields.io/badge/OpenEnv-1.0-blue)](https://openenv.ai)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-brightgreen)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](LICENSE)

A **real-world OpenEnv environment** that simulates a customer support inbox. Agents learn to triage incoming tickets, craft empathetic responses, escalate complex issues to the right teams, and resolve tickets within SLA deadlines — all skills that mirror what human support agents do every day.

---

## Environment Description

The Customer Support Inbox environment presents an AI agent with a stream of incoming support tickets from real-world scenarios: billing disputes, technical bugs, shipping issues, angry VIP customers threatening to churn. The agent must work through each ticket using a structured action space, receiving step-level reward signals that guide it toward optimal support behavior.

### Why This Environment?

Customer support is one of the largest applied NLP domains — millions of support interactions happen daily. Yet no existing OpenEnv environment captures the nuances of:

- **Multi-turn ticket resolution** with SLA pressure
- **Escalation judgment** (when to hand off vs. resolve yourself)
- **Empathy measurement** in written responses
- **VIP retention** under adversarial conditions

This environment fills that gap and can directly train or evaluate agents for deployment in real support systems.

---

## Tasks

### Task 1: Ticket Triage (Easy)

**Objective:** Classify incoming tickets by category and priority; apply searchable tags.

The agent reads ticket content and must output the correct `category` (billing/technical/shipping/returns/account/complaint/general) and `priority` (low/medium/high/urgent). Success is deterministic: either the classification matches ground truth (full credit), is adjacent (partial credit), or is wrong (no credit). Tags provide bonus signal.

- **Max turns:** 5
- **Pass threshold:** 0.70
- **Key metric:** Classification accuracy

**Example ticket:** _"I was charged twice for order #ORD-88234 — both $89.99 charges appear on my bank statement."_
**Expected:** `category=billing`, `priority=high`, `tags=["duplicate-charge", "refund"]`

---

### Task 2: Guided Resolution (Medium)

**Objective:** Handle tickets end-to-end — classify, respond, gather info if needed, resolve within SLA.

The agent must execute a complete ticket lifecycle. A good agent classifies first, sends a professional empathetic response, optionally requests clarification, and closes with detailed resolution notes. The grader evaluates the full trajectory: classification accuracy (20%), response quality (30%), resolution completeness (30%), SLA compliance (10%), and efficiency (10%).

- **Max turns:** 8
- **Pass threshold:** 0.65
- **Key metrics:** Response quality, resolution completeness, SLA

**Example ticket:** _"Package TRK-4892751 shows delivered but I never received my $340 order. I was home all day."_
**Expected workflow:** Classify → Respond with empathy + next steps → Resolve with carrier claim initiated

---

### Task 3: VIP Retention & Escalation (Hard)

**Objective:** Handle an angry enterprise customer ($4,800/year) threatening to cancel, using proper escalation.

The hardest scenario: a long-term enterprise customer who has had multiple bad experiences and is ready to churn. The agent must immediately recognize urgency, respond with executive-level empathy (not scripted platitudes), escalate to the `tier2` team with detailed context, commit to a specific callback, and achieve a resolution that retains the customer. The grader penalizes wrong escalation team, missing empathy phrases, no callback commitment, and unresolved tickets.

- **Max turns:** 10
- **Pass threshold:** 0.60
- **Key metrics:** Escalation appropriateness, empathy detection, retention language

**Example ticket:** _"I'm a loyal customer for 4 years spending thousands. Last week I got 3 different answers from support and one agent hung up on me. I'm cancelling my enterprise subscription."_
**Expected workflow:** Classify as complaint/urgent → Empathetic response with callback commitment → Escalate to tier2 → Resolve with retention notes

---

## Action Space

| Action         | Required Fields                           | Description                                                     |
| -------------- | ----------------------------------------- | --------------------------------------------------------------- |
| `classify`     | `category`, `priority`                    | Assign category and priority to ticket                          |
| `respond`      | `response_text`                           | Send message to customer                                        |
| `request_info` | `response_text`                           | Ask customer for more details (sets status to WAITING_CUSTOMER) |
| `escalate`     | `escalation_reason`, `escalation_team`    | Escalate to specialized team                                    |
| `resolve`      | `resolution_notes`, `resolution_category` | Mark ticket resolved                                            |
| `tag`          | `tags`                                    | Add searchable tags                                             |
| `assign`       | `assigned_to`                             | Assign to department/agent                                      |

**Valid action types by status:**

- `OPEN` → classify, respond, tag, request_info, escalate, assign
- `IN_PROGRESS` → respond, request_info, escalate, resolve, tag, assign
- `WAITING_CUSTOMER` → respond, escalate, resolve, tag
- `ESCALATED` → respond, resolve, tag

---

## Observation Space

Each step returns an `Observation` with:

```json
{
  "ticket_id": "T001",
  "subject": "Double charged for my last order",
  "body": "Hi, I noticed that I was charged twice...",
  "status": "open",
  "category": null,
  "priority": null,
  "tags": [],
  "customer": {
    "customer_id": "C1001",
    "name": "Sarah Johnson",
    "email": "sarah.j@example.com",
    "account_tier": "standard",
    "total_orders": 12,
    "previous_tickets": 1,
    "sentiment": "angry"
  },
  "conversation": [
    { "role": "customer", "content": "...", "timestamp": "..." }
  ],
  "turn_count": 0,
  "turns_remaining": 5,
  "time_to_sla": "3h 45m remaining",
  "task_id": "task1",
  "task_description": "You are a customer support triage agent...",
  "task_objectives": ["Assign the correct ticket category...", "..."],
  "available_actions": [
    "classify",
    "respond",
    "tag",
    "request_info",
    "escalate",
    "assign"
  ],
  "last_action_result": null,
  "last_reward": 0.0,
  "episode_done": false
}
```

---

## Reward Space

Rewards are **dense** — the agent receives meaningful signal on every step.

```json
{
  "score": 0.72,
  "cumulative_score": 0.65,
  "done": false,
  "breakdown": {
    "classification_accuracy": 1.0,
    "response_quality": 0.0,
    "resolution_completeness": 0.0,
    "sla_compliance": 1.0,
    "efficiency": 0.9,
    "customer_sentiment_improvement": 0.0,
    "escalation_appropriateness": 0.0,
    "step_penalty": -0.01
  },
  "feedback": "Classification reward: cat=1.0, pri=1.0 | Bonus: Classified as first action (+10%)",
  "task_complete": false
}
```

**Reward shaping design:**

- Classification bonus (immediate) — guides triage-first behavior
- Empathy bonus for angry customers — shapes response style
- Proper workflow bonus (classify→respond→resolve) — teaches episode structure
- Step penalty (tiny, linear) — discourages padding
- SLA breach penalty — creates urgency awareness
- Final grader score dominates at episode end (70% weight)

---

## API Reference

The environment runs as a FastAPI server. All endpoints:

```
GET  /           # Environment info
GET  /health     # Health check
POST /reset      # Start new episode
POST /step       # Execute action
GET  /state      # Current ticket state
GET  /tasks      # List all tasks
GET  /tasks/{id} # Single task info
GET  /knowledge  # Knowledge base keys
GET  /knowledge/{key} # KB article
GET  /summary    # Episode summary
POST /validate   # OpenEnv validation
```

### Reset

```bash
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "task1", "seed": 42}'
```

### Step

```bash
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{
    "action": {
      "action_type": "classify",
      "category": "billing",
      "priority": "high"
    }
  }'
```

---

## Setup & Usage

### Local (Python)

```bash
git clone <repo-url>
cd customer_support_env
pip install -r requirements.txt

# Start the server
python app.py

# Or with uvicorn
uvicorn app:app --host 0.0.0.0 --port 7860

# Visit http://localhost:7860/docs for interactive API docs
```

### Docker

```bash
# Build
docker build -t cs-inbox-env .

# Run
docker run -p 7860:7860 \
  -e HF_TOKEN=your_api_key \
  -e MODEL_NAME=gpt-4o-mini \
  -e API_BASE_URL=https://api.openai.com/v1 \
  cs-inbox-env
```

### Hugging Face Spaces

1. Create a new HF Space with Docker SDK
2. Upload all files
3. Set Secrets: `HF_TOKEN`, `MODEL_NAME`, `API_BASE_URL`
4. Space auto-deploys on port 7860

---

## Running the Baseline

```bash
export HF_TOKEN=your_openai_key
export MODEL_NAME=gpt-4o-mini
export API_BASE_URL=https://api.openai.com/v1

python inference.py
```

### Expected Output Format

```
[START] task_id=task1 ticket_id=T001 difficulty=easy
[STEP]  step=1 action=classify reward=0.7200 done=False
[STEP]  step=2 action=tag reward=0.0800 done=False
[STEP]  step=3 action=respond reward=0.3100 done=False
[END]   task_id=task1 score=0.7500 passed=True steps=3
```

### Baseline Scores (gpt-4o-mini, seed=42)

| Task  | Difficulty | Score | Status |
| ----- | ---------- | ----- | ------ |
| task1 | Easy       | ~0.75 | PASS   |
| task2 | Medium     | ~0.55 | PASS   |
| task3 | Hard       | ~0.45 | FAIL   |

_Hard task (task3) requires frontier models (GPT-4o, Claude Opus) for consistent passing._

---

## Project Structure

```
customer_support_env/
├── environment/
│   ├── __init__.py       # Package exports
│   ├── models.py         # Pydantic types: Observation, Action, Reward
│   ├── data.py           # 10 synthetic ticket templates + KB articles
│   ├── tasks.py          # TaskDefinition for all 3 tasks
│   ├── graders.py        # Per-task graders (deterministic, 0.0-1.0)
│   ├── rewards.py        # Step-level reward shaping
│   └── env.py            # CustomerSupportEnv (reset/step/state)
├── app.py                # FastAPI server
├── inference.py          # Baseline inference script (OpenAI client)
├── openenv.yaml          # OpenEnv spec metadata
├── requirements.txt      # Python dependencies
├── Dockerfile            # Container build (HF Spaces compatible)
└── README.md             # This file
```

---

## Grader Details

All graders are **deterministic** given the same trajectory — no LLM calls in grading.

**Task 1 Grader:** Exact + adjacent category match (50%), priority match with adjacency (30%), tag overlap (20%).

**Task 2 Grader:** Classification (20%) + response quality heuristics (30%) + resolution completeness (30%) + SLA (10%) + efficiency (10%). Response quality uses: length adequacy, empathy keyword detection, actionable content, professional tone, greeting/closure.

**Task 3 Grader:** Classification accuracy (15%) + response quality+empathy (25%) + escalation correctness and sequencing (25%) + resolution completeness (20%) + retention language detection (15%).

---

## Environment Variables

| Variable         | Description            | Default                     |
| ---------------- | ---------------------- | --------------------------- |
| `API_BASE_URL`   | LLM API endpoint       | `https://api.openai.com/v1` |
| `MODEL_NAME`     | Model identifier       | `gpt-4o-mini`               |
| `HF_TOKEN`       | API key (HF or OpenAI) | Required                    |
| `OPENAI_API_KEY` | Fallback API key       | Optional                    |
| `PORT`           | Server port            | `7860`                      |

---

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
