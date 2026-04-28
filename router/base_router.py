from abc import ABC, abstractmethod


class BaseRouter(ABC):
    def __init__(self):
        self.name = "BaseRouter"

    @abstractmethod
    def route(self, query: str, context: dict = None) -> tuple:
        """Return (agent_id, routing_latency, routing_cost)."""

    @abstractmethod
    def update(self, query: str, agent_id: str, status: str, exec_latency: float):
        """Incorporate execution feedback into router state."""

    def compute_reward(self, status: str, exec_latency: float) -> float:
        return 0.0

    def reset_state(self):
        """Reset any learned router state. Stateless routers may keep the no-op."""
        return None
