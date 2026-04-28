import random
import re


AGENT_A_RAG = "Agent_A_RAG"
AGENT_B_MATH = "Agent_B_Math"
AGENT_C_SUMMARIZE = "Agent_C_Summarize"

AGENT_IDS = [AGENT_A_RAG, AGENT_B_MATH, AGENT_C_SUMMARIZE]

HEALTH_TIMEOUT_PENALTY = -5.0
HEALTH_FAILED_PENALTY = -1.25
HEALTH_SUCCESS_RECOVERY = 0.4
HEALTH_DECAY = 0.92
HEALTH_MIN = -8.0
HEALTH_MAX = 1.0

MATH_PATTERNS = [
    r"\b(calculate|compute|solve|equation|sum|difference|integral|derivative|plus|minus|multiply|multiplied|divide|divided|times|how many|total|percent|ratio|fraction|average|mean|product)\b",
    r"\d+\s*[\+\-\*/]\s*\d+",
    r"\$[\d,]+",
]

SUMMARY_PATTERNS = [
    r"\b(summarize|summary|tldr|briefly|shorten|condense|overview|key points)\b",
    r"^summarize the following",
]

RAG_PATTERNS = [
    r"\b(who|what|where|when|which|whose)\b",
    r"\b(capital|director|invented|ceo|founded|distributed|university|river|city|country|film)\b",
]


def semantic_route_scores(query: str) -> dict[str, float]:
    """Deterministic multi-signal routing scores shared by heuristic routers."""
    query_lower = query.lower().strip()
    scores = {
        AGENT_A_RAG: 1.0,
        AGENT_B_MATH: 1.0,
        AGENT_C_SUMMARIZE: 1.0,
    }

    math_score = 0.0
    for pattern in MATH_PATTERNS:
        if re.search(pattern, query_lower):
            math_score += 1.0

    digit_ratio = sum(c.isdigit() for c in query) / max(len(query), 1)
    if digit_ratio > 0.05:
        math_score += 1.25
    if digit_ratio > 0.12:
        math_score += 0.75

    summary_score = 0.0
    for pattern in SUMMARY_PATTERNS:
        if re.search(pattern, query_lower):
            summary_score += 2.0
    if len(query) > 300 and math_score == 0:
        summary_score += 1.0
    if ":" in query and query_lower.startswith("summarize"):
        summary_score += 0.75

    rag_score = 0.0
    for pattern in RAG_PATTERNS:
        if re.search(pattern, query_lower):
            rag_score += 0.75
    if query_lower.endswith("?"):
        rag_score += 0.4
    if math_score == 0 and summary_score == 0:
        rag_score += 1.25

    scores[AGENT_B_MATH] += math_score * 1.5
    scores[AGENT_C_SUMMARIZE] += summary_score * 1.6
    scores[AGENT_A_RAG] += rag_score

    # Long article-like text should favor summarization over factual lookup.
    if len(query) > 500 and math_score == 0:
        scores[AGENT_C_SUMMARIZE] += 1.25

    return scores


def select_semantic_route(query: str, noise_rate: float = 0.0,
                          rng: random.Random | None = None) -> str:
    """Pick the highest-scoring semantic route, optionally with light noise."""
    rng = rng or random
    scores = semantic_route_scores(query)
    selected = max(scores, key=scores.get)

    if noise_rate > 0 and rng.random() < noise_rate:
        alternatives = [agent for agent in AGENT_IDS if agent != selected]
        selected = rng.choice(alternatives)
    return selected


def init_health_bias(agent_ids: list[str]) -> dict[str, float]:
    return {agent_id: 0.0 for agent_id in agent_ids}


def decay_health_biases(health_bias: dict[str, float], factor: float = HEALTH_DECAY):
    for agent_id, value in health_bias.items():
        decayed = value * factor
        if abs(decayed) < 0.05:
            decayed = 0.0
        health_bias[agent_id] = max(HEALTH_MIN, min(HEALTH_MAX, decayed))


def apply_health_feedback(health_bias: dict[str, float], agent_id: str, status: str):
    current = health_bias.get(agent_id, 0.0)
    if status == "TIMEOUT":
        updated = current + HEALTH_TIMEOUT_PENALTY
    elif status == "FAILED":
        updated = current + HEALTH_FAILED_PENALTY
    else:
        updated = current + HEALTH_SUCCESS_RECOVERY
    health_bias[agent_id] = max(HEALTH_MIN, min(HEALTH_MAX, updated))
