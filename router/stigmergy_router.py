"""
StigmergyRouter — Bio-Inspired Pheromone-Based Agent Router

Core innovation: instead of per-query pheromone tracking (which is too sparse),
we use CLUSTERED pheromone memory. Query embeddings are mapped to K centroids,
and pheromone scores accumulate at the cluster level. This enables generalization:
similar queries share pheromone trails, mimicking how ant pheromones create
TRAILS (not point deposits).

Pheromone update: P(a|c) ∝ φ(a,c) · e^{-λ·Δn}
where c = nearest cluster centroid, a = agent, λ = evaporation rate,
Δn = number of queries since last cluster update (logical timestep)
"""
import time
import math
import random
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from .base_router import BaseRouter
from .stigmergy_shared import PHEROMONE_PRIORS, clamp_pheromone, current_temperature


class StigmergyRouter(BaseRouter):
    _shared_extractor = None

    def __init__(self, agent_ids: list, evaporation_rate: float = 0.1,
                 n_clusters: int = 16, temperature: float = 1.0):
        super().__init__()
        self.name = "Ours_StigmergyRouter"
        self.agent_ids = agent_ids
        self.lam = evaporation_rate
        self.temperature = temperature
        self.n_clusters = n_clusters

        if StigmergyRouter._shared_extractor is None:
            try:
                print("Loading StigmergyRouter Extractor (all-MiniLM-L6-v2)...")
                StigmergyRouter._shared_extractor = SentenceTransformer('all-MiniLM-L6-v2')
            except Exception:
                print("WARNING: Could not load MiniLM. Falling back to hashed bag-of-words routing.")
                StigmergyRouter._shared_extractor = False
        self.extractor = StigmergyRouter._shared_extractor
        self._fallback_dim = 512

        # Pheromone memory: list of cluster entries
        # Each: {"centroid": np.array, "pheromones": {agent: score}, 
        #        "last_step": int, "count": int}
        self.memory = []
        self.similarity_threshold = 0.35  # Lower threshold for broader matching
        self._init_uniform = 1.0  # Initial pheromone score (uniform)
        self.query_count = 0  # Global logical timestep counter
        self.global_step = 0  # Monotonically increasing step for decay

        self._apply_pheromone_priors()

    def _apply_pheromone_priors(self):
        """Zero-Shot Pheromone Seeding: Provide biological 'instinct' priors 
        so the system doesn't start from 100% random routing."""
        for target_agent, canonical_queries in PHEROMONE_PRIORS.items():
            if target_agent not in self.agent_ids:
                continue

            for canonical_query in canonical_queries:
                q_vec = self._get_query_vector(canonical_query)
                pheromones = {a: self._init_uniform for a in self.agent_ids}
                pheromones[target_agent] = 8.0  # Strong prior signal

                self.memory.append({
                    "centroid": q_vec,
                    "pheromones": pheromones,
                    "last_step": 0,  # Logical timestep
                    "count": 5,  # Give it some weight to resist immediate drift
                })
        print(f"StigmergyRouter: Injected {len(self.memory)} zero-shot pheromone priors.")


    def _get_query_vector(self, query: str):
        if self.extractor:
            return self.extractor.encode(query, normalize_embeddings=True)

        vec = np.zeros(self._fallback_dim, dtype=float)
        for token in re.findall(r"\w+", query.lower()):
            vec[hash(token) % self._fallback_dim] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def _find_cluster(self, q_vec):
        """Find the nearest cluster for a query vector."""
        if not self.memory:
            return None, -1

        centroids = np.array([m["centroid"] for m in self.memory])
        # Cosine similarity (vectors are already normalized)
        sims = np.dot(centroids, q_vec)
        max_idx = np.argmax(sims)

        if sims[max_idx] > self.similarity_threshold:
            return self.memory[max_idx], sims[max_idx]
        return None, -1

    def _cluster_score_vector(self, cluster):
        if cluster is None:
            return np.array([self._init_uniform for _ in self.agent_ids], dtype=float)

        delta_n = self.global_step - cluster["last_step"]
        decay_factor = math.exp(-self.lam * delta_n)
        return np.array([
            cluster["pheromones"].get(a, self._init_uniform) * decay_factor
            for a in self.agent_ids
        ], dtype=float)

    def route(self, query: str, context: dict = None) -> tuple:
        start_time = time.perf_counter()

        q_vec = self._get_query_vector(query)
        self._last_query = query
        self._last_q_vec = q_vec
        cluster, sim = self._find_cluster(q_vec)

        if cluster is None:
            # Cold Start: Random selection — this IS the cold start penalty
            selected = random.choice(self.agent_ids)
            latency = time.perf_counter() - start_time
            self.query_count += 1
            self.global_step += 1
            return selected, latency, 0.0

        scores = self._cluster_score_vector(cluster)

        # Smooth temperature decay: T(n) = T_min + (T_max - T_min) * e^(-n/τ)
        # This is more principled than a hard step function
        current_temp = current_temperature(self.query_count, self.temperature)

        # Softmax with temperature → probabilistic sampling
        scores_scaled = scores / current_temp
        # Numerical stability
        scores_scaled -= np.max(scores_scaled)
        exp_scores = np.exp(scores_scaled)
        probs = exp_scores / np.sum(exp_scores)

        selected = np.random.choice(self.agent_ids, p=probs)

        # Track total queries for temp decay
        self.query_count += 1
        self.global_step += 1

        latency = time.perf_counter() - start_time
        return selected, latency, 0.0

    def reset_state(self):
        self.memory = []
        self.query_count = 0
        self.global_step = 0
        self._apply_pheromone_priors()

    def update(self, query: str, agent_id: str, status: str,
               exec_latency: float):
        if getattr(self, '_last_query', None) == query:
            q_vec = self._last_q_vec
        else:
            q_vec = self._get_query_vector(query)
        cluster, sim = self._find_cluster(q_vec)

        if cluster is None:
            # Create new cluster centroid
            cluster = {
                "centroid": q_vec.copy(),
                "pheromones": {a: self._init_uniform for a in self.agent_ids},
                "last_step": self.global_step,
                "count": 0,
            }
            self.memory.append(cluster)

            # Merge clusters if too many (keep it bounded)
            if len(self.memory) > self.n_clusters * 2:
                self._merge_closest_clusters()
        else:
            # Update centroid via running average (the cluster "moves" toward
            # new data, like ants reinforcing a trail path)
            n = cluster["count"]
            alpha = 1.0 / (n + 2)  # Decaying learning rate
            cluster["centroid"] = (1 - alpha) * cluster["centroid"] + alpha * q_vec
            # Re-normalize
            norm = np.linalg.norm(cluster["centroid"])
            if norm > 0:
                cluster["centroid"] /= norm

        # Compute reward signal
        # SUCCESS: strong positive reinforcement
        # TIMEOUT: negative signal (anti-pheromone penalty)
        # FAILED: neutral (0.0). Agent is healthy but weak. Let prior decay naturally.
        reward = self.compute_reward(status, exec_latency)

        # Update pheromone for the CHOSEN agent
        current_score = cluster["pheromones"].get(agent_id, self._init_uniform)
        cluster["pheromones"][agent_id] = clamp_pheromone(current_score + reward)

        cluster["last_step"] = self.global_step
        cluster["count"] += 1

    def compute_reward(self, status: str, exec_latency: float) -> float:
        if status == "SUCCESS":
            return 5.0 / (exec_latency + 0.5)
        if status == "TIMEOUT":
            return -3.0
        return 0.0

    def _merge_closest_clusters(self):
        """Merge the two most similar clusters to keep memory bounded."""
        if len(self.memory) < 2:
            return

        centroids = np.array([m["centroid"] for m in self.memory])
        # Pairwise cosine similarity
        sim_matrix = np.dot(centroids, centroids.T)
        np.fill_diagonal(sim_matrix, -1)  # Exclude self

        # Find most similar pair
        idx = np.unravel_index(np.argmax(sim_matrix), sim_matrix.shape)
        i, j = sorted(idx)

        # Merge: average centroids and pheromones
        c1, c2 = self.memory[i], self.memory[j]
        w1 = c1["count"] + 1
        w2 = c2["count"] + 1
        merged_centroid = (c1["centroid"] * w1 + c2["centroid"] * w2) / (w1 + w2)
        norm = np.linalg.norm(merged_centroid)
        if norm > 0:
            merged_centroid /= norm

        merged_pheromones = {}
        for a in self.agent_ids:
            p1 = c1["pheromones"].get(a, self._init_uniform)
            p2 = c2["pheromones"].get(a, self._init_uniform)
            merged_pheromones[a] = (p1 * w1 + p2 * w2) / (w1 + w2)

        merged = {
            "centroid": merged_centroid,
            "pheromones": merged_pheromones,
            "last_step": max(c1["last_step"], c2["last_step"]),
            "count": c1["count"] + c2["count"],
        }

        # Remove old, add merged
        self.memory = [m for k, m in enumerate(self.memory) if k not in (i, j)]
        self.memory.append(merged)
