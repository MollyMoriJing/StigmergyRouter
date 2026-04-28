"""
Health-aware semantic routing baseline.

This baseline represents the production-style alternative reviewers will ask
for: start from a strong semantic heuristic and add a lightweight health
feedback layer so timed-out agents quickly lose traffic.
"""
import time

from .base_router import BaseRouter
from .semantic_router_shared import (
    apply_health_feedback,
    decay_health_biases,
    init_health_bias,
    semantic_route_scores,
)


class SemanticFailoverRouter(BaseRouter):
    def __init__(self, agent_ids: list[str]):
        super().__init__()
        self.name = "Baseline_B4_SemanticFailover"
        self.agent_ids = agent_ids
        self.health_bias = init_health_bias(agent_ids)

    def route(self, query: str, context: dict = None) -> tuple:
        start_time = time.perf_counter()
        decay_health_biases(self.health_bias)

        semantic_scores = semantic_route_scores(query)
        combined_scores = {
            agent_id: semantic_scores.get(agent_id, 1.0) + self.health_bias.get(agent_id, 0.0)
            for agent_id in self.agent_ids
        }
        selected = max(combined_scores, key=combined_scores.get)

        latency = time.perf_counter() - start_time
        return selected, latency, 0.0

    def update(self, query: str, agent_id: str, status: str, exec_latency: float):
        apply_health_feedback(self.health_bias, agent_id, status)

    def reset_state(self):
        self.health_bias = init_health_bias(self.agent_ids)
