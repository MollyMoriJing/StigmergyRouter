import math


PHEROMONE_PRIORS = {
    "Agent_A_RAG": [
        "Who directed Jaws and which studio distributed it?",
        "What is the capital of France and which river runs through it?",
        "Which university did the inventor of the World Wide Web attend?",
    ],
    "Agent_B_Math": [
        "Calculate 152 plus 89.",
        "If John buys 5 apples for $2 each and 3 bananas for $1 each, what is the total cost?",
        "Solve the equation 5 * (3 + x) = 20.",
    ],
    "Agent_C_Summarize": [
        "Summarize the following article into three bullet points.",
        "Give me a brief overview of this report.",
        "Condense this passage into a short summary.",
    ],
}


def current_temperature(query_count: int, max_temperature: float, min_temperature: float = 0.15, decay_constant: float = 30.0) -> float:
    return min_temperature + (max_temperature - min_temperature) * math.exp(-query_count / decay_constant)


def clamp_pheromone(score: float, floor: float = 0.01, ceiling: float = 10.0) -> float:
    return max(floor, min(ceiling, score))
