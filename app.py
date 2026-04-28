import pandas as pd
import streamlit as st

from agents.agent_a_rag import RAGAgent
from agents.agent_b_math import MathAgent
from agents.agent_c_summarize import SummarizeAgent
from evaluation.metrics import heartbeat_status
from router.fast_stigmergy_router import FastStigmergyRouter
from router.llm_router import LLMRouter
from router.semantic_failover_router import SemanticFailoverRouter
from router.stigmergy_router import StigmergyRouter

st.set_page_config(page_title="StigmergyRouter Demo", layout="wide")

DEMO_RAG_CONTEXT = [
    ["Apple", [
        "Apple was founded in 1976 by Steve Jobs, Steve Wozniak, and Ronald Wayne.",
        "Tim Cook is the CEO of Apple."
    ]],
    ["France", [
        "Paris is the capital of France.",
        "The Seine river runs through Paris."
    ]],
    ["Jaws", [
        "Jaws is a 1975 American thriller film directed by Steven Spielberg.",
        "Universal Pictures distributed Jaws."
    ]],
    ["Web", [
        "Tim Berners-Lee invented the World Wide Web.",
        "Tim Berners-Lee studied at The Queen's College, Oxford."
    ]],
    ["Rome", [
        "Rome is the capital city of Italy.",
        "Rome was the center of the Roman Empire."
    ]],
]

DEMO_SCENARIOS = {
    "Math routing (healthy)": {
        "query": "Calculate the sum of 152 and 89.",
        "query_type": "math",
        "description": "Healthy system. The router should favor the math specialist and receive a positive heartbeat.",
    },
    "RAG factual lookup": {
        "query": "Who directed Jaws?",
        "query_type": "rag",
        "description": "A factual query that should route to the retrieval specialist.",
    },
    "Summarization task": {
        "query": "Summarize this paragraph: Rome was the center of the Roman Empire and remains the capital city of Italy.",
        "query_type": "summarize",
        "description": "A summarization request with strong lexical cues for the summarizer.",
    },
    "Fault recovery demo": {
        "query": "What is 37 multiplied by 12?",
        "query_type": "math",
        "description": "Use this after breaking the math agent to show timeout penalty and failed-agent avoidance.",
    },
}

FAULT_CASES = {
    "Math specialist": {
        "agent_id": "Agent_B_Math",
        "healthy_query": DEMO_SCENARIOS["Math routing (healthy)"]["query"],
        "recovery_query": DEMO_SCENARIOS["Fault recovery demo"]["query"],
        "label": "math specialist",
    },
    "RAG specialist": {
        "agent_id": "Agent_A_RAG",
        "healthy_query": DEMO_SCENARIOS["RAG factual lookup"]["query"],
        "recovery_query": "Who invented the World Wide Web?",
        "label": "RAG specialist",
    },
}

AGENT_LABELS = {
    "Agent_A_RAG": "RAG specialist",
    "Agent_B_Math": "Math specialist",
    "Agent_C_Summarize": "Summarizer",
}

EXPECTED_AGENT = {
    "rag": "Agent_A_RAG",
    "math": "Agent_B_Math",
    "summarize": "Agent_C_Summarize",
}

st.title("StigmergyRouter Demo")
st.caption("Interactive CAIS system demo for low-overhead adaptive routing and fault-aware self-healing.")


@st.cache_resource
def load_system():
    agents = {
        "Agent_A_RAG": RAGAgent(),
        "Agent_B_Math": MathAgent(),
        "Agent_C_Summarize": SummarizeAgent(),
    }
    stig_router = StigmergyRouter(agent_ids=list(agents.keys()), evaporation_rate=0.1)
    fast_router = FastStigmergyRouter(agent_ids=list(agents.keys()), evaporation_rate=0.1)
    # Keep this baseline deterministic for the demo: the sidebar labels it as
    # "Static Semantic Heuristic", so the Ollama auto-detect path must be
    # disabled even if the demo machine happens to be running Ollama.
    llm_router = LLMRouter(detect_ollama=False)
    semantic_failover_router = SemanticFailoverRouter(agent_ids=list(agents.keys()))
    return agents, stig_router, fast_router, llm_router, semantic_failover_router


def reset_router_state(router):
    router.reset_state()


def build_demo_context(query: str):
    return DEMO_RAG_CONTEXT


def infer_query_type(query: str) -> str:
    q = query.lower().strip()
    if any(token in q for token in ["summarize", "summary", "tl;dr"]):
        return "summarize"
    if any(token in q for token in ["calculate", "sum", "plus", "minus", "multiply", "multiplied", "divide"]):
        return "math"
    if any(ch.isdigit() for ch in q) and any(op in q for op in ["+", "-", "*", "/", " x "]):
        return "math"
    return "rag"


def outcome_summary(query_type: str, selected_agent: str, status: str,
                    fault_matches_query: bool, faulted_agent_id: str = None) -> tuple[str, str]:
    expected_agent = EXPECTED_AGENT[query_type]
    if status == "TIMEOUT":
        return (
            "Timeout observed",
            "The selected agent failed to respond. The router applies a negative pheromone penalty and should route away from that trail next time.",
        )
    if fault_matches_query and faulted_agent_id:
        if selected_agent != faulted_agent_id:
            return (
                "Failed agent avoided",
                "This is the self-healing behavior the demo is meant to show: the router kept the request alive by avoiding the crashed specialist.",
            )
        return (
            "Still routed into the failed specialist",
            "This is a useful failure case. The router still trusted the old trail and was penalized for it.",
        )
    if selected_agent == expected_agent and status == "SUCCESS":
        return (
            "Healthy route",
            "The router selected the expected specialist and received a valid execution heartbeat.",
        )
    if status == "SUCCESS":
        return (
            "Service stayed alive",
            "The system produced a valid response, but it did not choose the expected specialist for this query type.",
        )
    return (
        "No useful output",
        "The selected agent returned an empty or invalid response, so the router received no positive pheromone deposit.",
    )


def set_fault_state(agents: dict, faulted_agent_id: str = None):
    for agent in agents.values():
        agent.degraded = False
    if faulted_agent_id:
        agents[faulted_agent_id].degraded = True


def router_display_name(router_choice: str) -> str:
    return "StigmergyRouter" if "Semantic" in router_choice else "FastStigmergyRouter"


def active_router_for_choice(router_choice: str, stig_router, fast_router):
    return stig_router if "Semantic" in router_choice else fast_router


def ensure_manual_routers(agent_ids: list):
    if "manual_stig_router" not in st.session_state:
        st.session_state.manual_stig_router = StigmergyRouter(agent_ids=agent_ids, evaporation_rate=0.1)
    if "manual_fast_router" not in st.session_state:
        st.session_state.manual_fast_router = FastStigmergyRouter(agent_ids=agent_ids, evaporation_rate=0.1)
    if "manual_llm_router" not in st.session_state:
        st.session_state.manual_llm_router = LLMRouter(detect_ollama=False)
    if "manual_semantic_failover_router" not in st.session_state:
        st.session_state.manual_semantic_failover_router = SemanticFailoverRouter(agent_ids=agent_ids)


def manual_router_for_choice(router_choice: str):
    if "Semantic" in router_choice:
        return st.session_state.manual_stig_router
    return st.session_state.manual_fast_router


def reset_manual_routers():
    if "manual_stig_router" in st.session_state:
        reset_router_state(st.session_state.manual_stig_router)
    if "manual_fast_router" in st.session_state:
        reset_router_state(st.session_state.manual_fast_router)
    if "manual_llm_router" in st.session_state:
        reset_router_state(st.session_state.manual_llm_router)
    if "manual_semantic_failover_router" in st.session_state:
        reset_router_state(st.session_state.manual_semantic_failover_router)


def append_demo_event(history: list, event: dict) -> list:
    return [event] + history[:5]


def reset_story_state():
    st.session_state.story_history = []
    st.session_state.story_current_batch = []
    st.session_state.story_pre_fault = {}
    st.session_state.story_post_fault = {}
    st.session_state.story_faulted_agent_id = None
    st.session_state.story_recovery_batch = 0


def execute_agent(agent_id: str, agents, query_input: str):
    agent = agents[agent_id]
    if agent_id == "Agent_A_RAG":
        return agent.process(query_input, context=build_demo_context(query_input))
    if agent_id == "Agent_B_Math":
        return agent.process(query_input, metadata=None)
    return agent.process(query_input)


def run_query(our_router, agents, baseline_router, query_input: str):
    query_type = infer_query_type(query_input)
    selected_agent, routing_latency, _ = our_router.route(query_input)
    prediction, exec_latency = execute_agent(selected_agent, agents, query_input)
    status = heartbeat_status(prediction)
    reward = our_router.compute_reward(status, exec_latency)
    our_router.update(query_input, selected_agent, status, exec_latency)

    baseline_agent, baseline_latency, _ = baseline_router.route(query_input)
    baseline_prediction, baseline_exec_latency = execute_agent(baseline_agent, agents, query_input)
    baseline_status = heartbeat_status(baseline_prediction)
    baseline_router.update(query_input, baseline_agent, baseline_status, baseline_exec_latency)
    return {
        "query": query_input,
        "query_type": query_type,
        "selected_agent": selected_agent,
        "prediction": prediction,
        "status": status,
        "reward": reward,
        "routing_latency": routing_latency,
        "baseline_agent": baseline_agent,
        "baseline_latency": baseline_latency,
        "baseline_prediction": baseline_prediction,
        "baseline_status": baseline_status,
        "baseline_exec_latency": baseline_exec_latency,
    }


def baseline_display_name(baseline_choice: str) -> str:
    if "Failover" in baseline_choice:
        return "Semantic + Failover"
    return "Static Semantic Heuristic"


def baseline_router_for_choice(baseline_choice: str, llm_router, semantic_failover_router):
    if "Failover" in baseline_choice:
        return semantic_failover_router
    return llm_router


def manual_baseline_router_for_choice(baseline_choice: str):
    if "Failover" in baseline_choice:
        return st.session_state.manual_semantic_failover_router
    return st.session_state.manual_llm_router


def current_cluster_pheromones(router) -> dict:
    if not router.memory:
        return {}
    latest = max(router.memory, key=lambda item: item.get("last_step", -1))
    return {agent_id: round(score, 3) for agent_id, score in latest["pheromones"].items()}


def story_event_row(phase: str, batch: int, attempt: int, result: dict, faulted_agent_id: str) -> dict:
    return {
        "Phase": phase,
        "Batch": batch,
        "Attempt": attempt,
        "Ours route": AGENT_LABELS[result["selected_agent"]],
        "Ours alive": "YES" if result["status"] != "TIMEOUT" else "NO",
        "Baseline route": AGENT_LABELS.get(result["baseline_agent"], result["baseline_agent"]),
        "Baseline alive": "YES" if result["baseline_status"] != "TIMEOUT" else "NO",
        "Ours feedback-driven avoidance": "YES" if phase == "Recovery" and result["selected_agent"] != faulted_agent_id else ("NO" if phase == "Recovery" else "N/A"),
        "Baseline avoidance": "YES" if phase == "Recovery" and result["baseline_agent"] != faulted_agent_id else ("NO" if phase == "Recovery" else "N/A"),
        "Ours latency ms": round(result["routing_latency"] * 1000, 2),
        "Baseline latency ms": round(result["baseline_latency"] * 1000, 2),
    }


def first_successful_recovery_step(recovery_rows: pd.DataFrame, column_name: str) -> str:
    if recovery_rows.empty:
        return "N/A"
    hits = recovery_rows.index[recovery_rows[column_name] == "YES"].tolist()
    if not hits:
        return "No recovery yet"
    first_pos = recovery_rows.index.get_loc(hits[0]) + 1
    return str(first_pos)


def render_agent_flow(selected_agent: str, router_label: str, faulted_agent_id: str = None):
    def card(label: str, active: bool = False, faulted: bool = False) -> str:
        border = "#f97316" if active else "#d1d5db"
        background = "#fff7ed" if active else "#ffffff"
        text = "#111827"
        status = ""
        icon = "🐜 " if active and not faulted else ""
        if faulted:
            border = "#dc2626"
            background = "#fef2f2"
            status = "<div style='color:#dc2626;font-weight:700;margin-top:6px'>🚨 FAILED</div>"
            if active: icon = "💥 "
        shadow = "box-shadow: 0 4px 12px rgba(249,115,22,0.3);" if active else ""
        return (
            f"<div style='border:3px solid {border};border-radius:14px;padding:14px;"
            f"background:{background};min-height:92px;transition:all 0.3s ease;{shadow}'>"
            f"<div style='font-size:15px;font-weight:700;color:{text}'>{icon}{label}</div>"
            f"{status}</div>"
        )

    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:10px;margin:8px 0 18px 0;flex-wrap:wrap">
            <div style="border:2px solid #94a3b8;border-radius:14px;padding:14px;background:#f8fafc;min-width:160px">
                <div style="font-size:14px;font-weight:700;color:#0f172a">Incoming Query</div>
            </div>
            <div style="font-size:28px;color:#64748b">→</div>
            <div style="border:2px solid #3b82f6;border-radius:14px;padding:14px;background:#eff6ff;min-width:180px">
                <div style="font-size:14px;font-weight:700;color:#1d4ed8">{router_label}</div>
            </div>
            <div style="font-size:28px;color:#64748b">→</div>
            {card("RAG specialist", active=selected_agent == "Agent_A_RAG", faulted=faulted_agent_id == "Agent_A_RAG")}
            {card("Math specialist", active=selected_agent == "Agent_B_Math", faulted=faulted_agent_id == "Agent_B_Math")}
            {card("Summarizer", active=selected_agent == "Agent_C_Summarize", faulted=faulted_agent_id == "Agent_C_Summarize")}
        </div>
        """,
        unsafe_allow_html=True,
    )
agents, stig_router, fast_router, llm_router, semantic_failover_router = load_system()
ensure_manual_routers(list(agents.keys()))

if "query_input" not in st.session_state:
    st.session_state.query_input = DEMO_SCENARIOS["Math routing (healthy)"]["query"]
if "event_log" not in st.session_state:
    st.session_state.event_log = []
if "story_history" not in st.session_state:
    st.session_state.story_history = []
if "story_pre_fault" not in st.session_state:
    st.session_state.story_pre_fault = {}
if "story_post_fault" not in st.session_state:
    st.session_state.story_post_fault = {}
if "story_current_batch" not in st.session_state:
    st.session_state.story_current_batch = []
if "story_faulted_agent_id" not in st.session_state:
    st.session_state.story_faulted_agent_id = None
if "story_recovery_batch" not in st.session_state:
    st.session_state.story_recovery_batch = 0

st.sidebar.header("System Controls")
router_choice = st.sidebar.radio(
    "Our router variant",
    ["StigmergyRouter (Semantic)", "FastStigmergyRouter (TF-IDF)"],
    help="Compare the full embedding router with the faster TF-IDF approximation.",
)
baseline_choice = st.sidebar.selectbox(
    "Live baseline",
    ["Static Semantic Heuristic (demo)", "Semantic + Failover (paper baseline)"],
    help="The heuristic baseline makes the mechanism contrast easier to see live. The failover baseline matches the stronger offline paper comparison.",
)
st.sidebar.caption(
    "Default baseline is for mechanism clarity; the paper reports the stronger Semantic+Failover comparison."
)

if st.sidebar.button("Clear Router Memory"):
    reset_router_state(stig_router)
    reset_router_state(fast_router)
    reset_router_state(semantic_failover_router)
    reset_manual_routers()
    st.session_state.event_log = []
    reset_story_state()
    st.sidebar.success("Memory cleared.")

story_tab, manual_tab, reviewer_tab = st.tabs(["Fault Comparison", "Manual Explorer", "Reviewer Mode"])

with story_tab:
    st.subheader("Fault Comparison")
    st.markdown(
        "**One question:** after a capability-specific specialist fails, does the router keep choosing it or learn to avoid it?"
    )
    st.info(
        "**Recorded demo path:** Seed healthy trail → Crash selected specialist → Run recovery attempts. "
        "Watch **alive** and **failed-agent avoidance** first; inspect mechanism details only after recovery behavior is visible."
    )
    if "Failover" in baseline_choice:
        st.caption("This live comparison uses the stronger Semantic + Failover baseline from the paper.")
    else:
        st.caption("This live comparison is a mechanism demo for post-fault adaptation. The paper includes stronger offline baselines than the default one shown here.")

    fault_case_name = st.selectbox("Fault case", list(FAULT_CASES.keys()), help="Choose which specialist to take offline during the comparison.")
    fault_case = FAULT_CASES[fault_case_name]
    faulted_agent_id = fault_case["agent_id"]
    st.caption(
        f"Why this fault is semantic-type-specific: the {fault_case['label']} is a dedicated capability module. "
        f"Queries that normally rely on it now risk timing out; other query families should keep using their own specialists."
    )

    if not st.session_state.story_history:
        current_stage_idx = 0
    elif st.session_state.story_faulted_agent_id and st.session_state.story_recovery_batch > 0:
        current_stage_idx = 2
    elif st.session_state.story_faulted_agent_id:
        current_stage_idx = 1
    else:
        current_stage_idx = 0  # seed finished but no crash yet — still "between 0 and 1"

    stage_defs = [
        ("Seed", f"Run healthy queries for the {fault_case['label']} so both routers see the same workload."),
        ("Crash", f"Take the {fault_case['label']} offline. Routers that keep choosing it will now time out."),
        ("Recover", "Repeat post-fault queries and compare who stays alive and who avoids the failed agent."),
    ]

    step_cols = st.columns(3)
    for idx, ((title, blurb), col) in enumerate(zip(stage_defs, step_cols)):
        if idx < current_stage_idx:
            marker, border, bg, fg = "✅", "#16a34a", "#ecfdf5", "#065f46"
        elif idx == current_stage_idx:
            marker, border, bg, fg = "▶", "#f97316", "#fff7ed", "#9a3412"
        else:
            marker, border, bg, fg = "▫", "#cbd5e1", "#f8fafc", "#64748b"
        with col:
            st.markdown(
                f"""
                <div style='border:2px solid {border};border-radius:12px;padding:12px 14px;background:{bg};min-height:92px'>
                    <div style='font-size:13px;font-weight:700;color:{fg};letter-spacing:0.05em;text-transform:uppercase'>{marker} Step {idx+1} / 3 · {title}</div>
                    <div style='font-size:13px;color:{fg};margin-top:6px;line-height:1.35'>{blurb}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    story_router = active_router_for_choice(router_choice, stig_router, fast_router)
    story_baseline_router = baseline_router_for_choice(baseline_choice, llm_router, semantic_failover_router)
    baseline_name = baseline_display_name(baseline_choice)
    active_router_name = router_display_name(router_choice)
    action_col1, action_col2, action_col3 = st.columns(3)
    with action_col1:
        if st.button("1. Seed Healthy Trail", type="primary", width="stretch"):
            reset_router_state(story_router)
            reset_router_state(story_baseline_router)
            set_fault_state(agents)
            reset_story_state()
            healthy_query = fault_case["healthy_query"]
            for attempt in range(1, 4):
                result = run_query(story_router, agents, story_baseline_router, healthy_query)
                st.session_state.story_history.append(story_event_row("Healthy", 0, attempt, result, faulted_agent_id))
            st.session_state.story_pre_fault = current_cluster_pheromones(story_router)
            st.toast("Healthy trail seeded with 3 pre-fault queries.", icon="✅")
    with action_col2:
        if st.button("2. Crash Selected Specialist", width="stretch"):
            st.session_state.story_faulted_agent_id = faulted_agent_id
            set_fault_state(agents, st.session_state.story_faulted_agent_id)
            st.toast(f"{fault_case['label'].capitalize()} offline. Post-fault queries now test recovery behavior.", icon="🚨")
    with action_col3:
        if st.button("3. Run Recovery Attempts", width="stretch"):
            active_story_fault = st.session_state.story_faulted_agent_id or faulted_agent_id
            set_fault_state(agents, active_story_fault)
            batch_id = st.session_state.story_recovery_batch + 1
            batch_rows = []
            recovery_query = fault_case["recovery_query"]
            for attempt in range(1, 4):
                result = run_query(story_router, agents, story_baseline_router, recovery_query)
                row = story_event_row("Recovery", batch_id, attempt, result, active_story_fault)
                batch_rows.append(row)
                st.session_state.story_history.append(row)
            st.session_state.story_current_batch = batch_rows
            st.session_state.story_recovery_batch = batch_id
            st.session_state.story_post_fault = current_cluster_pheromones(story_router)
            st.toast("Finished one 3-query recovery batch.", icon="📈")

    story_history = pd.DataFrame(st.session_state.story_history)
    if not story_history.empty and "Batch" not in story_history.columns:
        reset_story_state()
        story_history = pd.DataFrame(st.session_state.story_history)
    healthy_rows = story_history[story_history["Phase"] == "Healthy"] if not story_history.empty else pd.DataFrame()
    recovery_rows = pd.DataFrame(st.session_state.story_current_batch)
    cumulative_recovery_rows = (
        story_history[story_history["Phase"] == "Recovery"].copy()
        if not story_history.empty
        else pd.DataFrame()
    )
    stage_notes = [
        "Click Seed Healthy Trail to initialize a clean route before the fault.",
        "Healthy trail seeded. Crash the selected specialist next.",
        "The selected specialist is offline. Run recovery attempts next.",
        "Current batch and cumulative metrics now summarize post-fault behavior.",
    ]
    if story_history.empty:
        stage_note_idx = 0
    elif st.session_state.story_faulted_agent_id and st.session_state.story_recovery_batch > 0:
        stage_note_idx = 3
    elif st.session_state.story_faulted_agent_id:
        stage_note_idx = 2
    else:
        stage_note_idx = 1
    st.caption(stage_notes[stage_note_idx])

    summary_col1, summary_col2, summary_col3, summary_col4, summary_col5 = st.columns(5)
    with summary_col1:
        ours_alive = int((recovery_rows["Ours alive"] == "YES").sum()) if not recovery_rows.empty else 0
        st.metric("Ours alive in current batch", f"{ours_alive}/{len(recovery_rows)}" if not recovery_rows.empty else "0/0")
    with summary_col2:
        base_alive = int((recovery_rows["Baseline alive"] == "YES").sum()) if not recovery_rows.empty else 0
        st.metric("Baseline alive in current batch", f"{base_alive}/{len(recovery_rows)}" if not recovery_rows.empty else "0/0")
    with summary_col3:
        ours_avoids = int((recovery_rows["Ours feedback-driven avoidance"] == "YES").sum()) if not recovery_rows.empty else 0
        st.metric("Ours: feedback-driven avoidance", f"{ours_avoids}/{len(recovery_rows)}" if not recovery_rows.empty else "0/0")
    with summary_col4:
        base_avoids = int((recovery_rows["Baseline avoidance"] == "YES").sum()) if not recovery_rows.empty else 0
        st.metric("Baseline: static avoidance", f"{base_avoids}/{len(recovery_rows)}" if not recovery_rows.empty else "0/0")
    with summary_col5:
        st.metric(
            "Queries until our recovery",
            first_successful_recovery_step(recovery_rows, "Ours feedback-driven avoidance"),
        )

    if healthy_rows.empty and recovery_rows.empty:
        st.info("Start with Seed Healthy Trail. Until then, this page has not run any clean demo state.")
    elif not recovery_rows.empty and (recovery_rows["Ours feedback-driven avoidance"] == "YES").any():
        st.success(f"This is the defensible advantage: our router learns from timeout feedback and reroutes away from the failed specialist, while {baseline_name} remains a baseline comparison point.")
    elif not recovery_rows.empty:
        st.warning("The post-fault difference is not strong yet. Run another recovery batch before claiming an advantage.")
    st.caption("Top-line metrics summarize the current 3-query batch. Cumulative recovery totals are shown below.")

    cumulative_col1, cumulative_col2, cumulative_col3, cumulative_col4 = st.columns(4)
    with cumulative_col1:
        ours_alive_cum = int((cumulative_recovery_rows["Ours alive"] == "YES").sum()) if not cumulative_recovery_rows.empty else 0
        st.metric("Ours cumulative alive", f"{ours_alive_cum}/{len(cumulative_recovery_rows)}" if not cumulative_recovery_rows.empty else "0/0")
    with cumulative_col2:
        base_alive_cum = int((cumulative_recovery_rows["Baseline alive"] == "YES").sum()) if not cumulative_recovery_rows.empty else 0
        st.metric("Baseline cumulative alive", f"{base_alive_cum}/{len(cumulative_recovery_rows)}" if not cumulative_recovery_rows.empty else "0/0")
    with cumulative_col3:
        ours_avoids_cum = int((cumulative_recovery_rows["Ours feedback-driven avoidance"] == "YES").sum()) if not cumulative_recovery_rows.empty else 0
        st.metric("Ours cumulative avoidance", f"{ours_avoids_cum}/{len(cumulative_recovery_rows)}" if not cumulative_recovery_rows.empty else "0/0")
    with cumulative_col4:
        base_avoids_cum = int((cumulative_recovery_rows["Baseline avoidance"] == "YES").sum()) if not cumulative_recovery_rows.empty else 0
        st.metric("Baseline cumulative avoidance", f"{base_avoids_cum}/{len(cumulative_recovery_rows)}" if not cumulative_recovery_rows.empty else "0/0")

    visual_col1, visual_col2 = st.columns([1.45, 1.15])
    with visual_col1:
        st.markdown("**Recovery comparison summary**")
        if not recovery_rows.empty:
            comparison_summary = pd.DataFrame([
                {
                    "Router": active_router_name,
                    "Alive after fault": f"{ours_alive}/{len(recovery_rows)}",
                    "Avoidance type": "Feedback-driven",
                    "Failed-agent avoidance": f"{ours_avoids}/{len(recovery_rows)}",
                    "Mean routing latency (ms)": round(recovery_rows["Ours latency ms"].mean(), 2),
                },
                {
                    "Router": baseline_name,
                    "Alive after fault": f"{base_alive}/{len(recovery_rows)}",
                    "Avoidance type": "Static" if "Failover" not in baseline_choice else "Health-aware failover",
                    "Failed-agent avoidance": f"{base_avoids}/{len(recovery_rows)}",
                    "Mean routing latency (ms)": round(recovery_rows["Baseline latency ms"].mean(), 2),
                },
            ])
            st.dataframe(comparison_summary, width="stretch", hide_index=True)
            trend_df = pd.DataFrame({
                "Attempt": range(1, len(recovery_rows) + 1),
                "Ours alive": (recovery_rows["Ours alive"] == "YES").astype(int).tolist(),
                "Ours avoidance": (recovery_rows["Ours feedback-driven avoidance"] == "YES").astype(int).tolist(),
                "Baseline alive": (recovery_rows["Baseline alive"] == "YES").astype(int).tolist(),
                "Baseline avoidance": (recovery_rows["Baseline avoidance"] == "YES").astype(int).tolist(),
            }).set_index("Attempt")
            st.caption("Recovery trend over repeated post-fault probes")
            st.line_chart(trend_df, height=220)
        elif not story_history.empty:
            st.caption("Recovery summary appears after post-fault attempts are run.")
        else:
            st.caption("No story events yet.")
    with visual_col2:
        st.markdown("**Before vs. after the obstacle (ours only)**")
        compare_cols = st.columns(2)
        with compare_cols[0]:
            st.caption("Before fault")
            if st.session_state.story_pre_fault:
                before_df = pd.DataFrame({
                    "Agent": [AGENT_LABELS[agent_id] for agent_id in st.session_state.story_pre_fault.keys()],
                    "Pheromone": list(st.session_state.story_pre_fault.values()),
                })
                st.bar_chart(before_df.set_index("Agent"), height=220)
            else:
                st.caption("No pre-fault snapshot yet.")
        with compare_cols[1]:
            st.caption("After recovery")
            if st.session_state.story_post_fault:
                after_df = pd.DataFrame({
                    "Agent": [AGENT_LABELS[agent_id] for agent_id in st.session_state.story_post_fault.keys()],
                    "Pheromone": list(st.session_state.story_post_fault.values()),
                })
                st.bar_chart(after_df.set_index("Agent"), height=220)
            else:
                st.caption("No post-fault snapshot yet.")

    with st.expander("Mechanism view (secondary)", expanded=True):
        compare_col1, compare_col2 = st.columns(2)
        with compare_col1:
            st.markdown(f"### {active_router_name}")
            if not story_history.empty:
                last_selected = "Agent_B_Math"
                last_phase_faulted = not recovery_rows.empty
                source_rows = recovery_rows if not recovery_rows.empty else healthy_rows
                if not source_rows.empty:
                    last_label = source_rows.iloc[-1]["Ours route"]
                    reverse_labels = {label: agent_id for agent_id, label in AGENT_LABELS.items()}
                    last_selected = reverse_labels[last_label]
                    render_agent_flow(last_selected, active_router_name, faulted_agent_id if last_phase_faulted else None)
            else:
                st.caption("No story events yet.")
        with compare_col2:
            st.markdown(f"### {baseline_name}")
            if not story_history.empty:
                last_selected = "Agent_B_Math"
                last_phase_faulted = not recovery_rows.empty
                source_rows = recovery_rows if not recovery_rows.empty else healthy_rows
                if not source_rows.empty:
                    last_label = source_rows.iloc[-1]["Baseline route"]
                    reverse_labels = {label: agent_id for agent_id, label in AGENT_LABELS.items()}
                    last_selected = reverse_labels[last_label]
                    render_agent_flow(last_selected, baseline_name, faulted_agent_id if last_phase_faulted else None)
            else:
                st.caption("No story events yet.")

with manual_tab:
    st.subheader("Manual Query Explorer")
    st.caption("Use this after the main story. It is for probing router behavior, not for the first 30 seconds of the demo.")
    st.caption("Demo scope note: the built-in RAG context only covers 5 preset topics (Apple, France, Jaws, Web, Rome). Free-form factual queries outside those topics may fail because retrieval context is missing; that is a demo-scope limitation, not necessarily a routing failure.")

    manual_memory_mode = st.toggle(
        "Use shared live router memory",
        value=False,
        help="Off by default. When disabled, manual probes use a separate persistent router memory so results are not polluted by the fault-story history.",
    )
    if manual_memory_mode:
        st.caption("Manual probes are currently using the shared live router memory.")
    else:
        reset_col1, reset_col2 = st.columns([1, 3])
        with reset_col1:
            if st.button("Reset manual memory", width="stretch"):
                reset_manual_routers()
        with reset_col2:
            st.caption("Manual probes are isolated from the fault-story memory for both the active router and the baseline, but they do persist across repeated manual runs until you reset them.")

    manual_fault_case = st.selectbox(
        "Manual fault case",
        ["No fault"] + list(FAULT_CASES.keys()),
        help="Optional: explore how a specific failed specialist affects one-off manual queries.",
    )
    manual_faulted_agent_id = None if manual_fault_case == "No fault" else FAULT_CASES[manual_fault_case]["agent_id"]
    set_fault_state(agents, manual_faulted_agent_id)

    scenario_cols = st.columns(len(DEMO_SCENARIOS))
    for idx, (scenario_name, scenario) in enumerate(DEMO_SCENARIOS.items()):
        with scenario_cols[idx]:
            if st.button(scenario_name, key=f"scenario_{idx}", width="stretch"):
                st.session_state.query_input = scenario["query"]

    selected_scenario = next(
        (name for name, scenario in DEMO_SCENARIOS.items() if scenario["query"] == st.session_state.query_input),
        None,
    )
    if selected_scenario:
        st.caption(DEMO_SCENARIOS[selected_scenario]["description"])

    query_type = infer_query_type(st.session_state.query_input)
    expected_agent = EXPECTED_AGENT[query_type]
    active_router_name = router_display_name(router_choice)
    st.caption("`infer_query_type()` is an evaluation-side ground-truth estimator used only for demo interpretation (for example, expected specialist labels). It is not a component of the router itself.")

    status_col1, status_col2, status_col3, status_col4 = st.columns(4)
    with status_col1:
        st.metric("Scenario type", query_type.upper())
    with status_col2:
        st.metric("Expected specialist", AGENT_LABELS[expected_agent])
    with status_col3:
        st.metric("Fault state", manual_fault_case if manual_fault_case != "No fault" else "Healthy")
    with status_col4:
        st.metric("Active router", active_router_name)

    query_input = st.text_area(
        "Query",
        key="query_input",
        help="Preset examples are easiest to understand during a live demo, but you can type any query here.",
    )

    if st.button("Route and Execute", key="manual_route", type="primary"):
        our_router = (
            active_router_for_choice(router_choice, stig_router, fast_router)
            if manual_memory_mode
            else manual_router_for_choice(router_choice)
        )
        baseline_router = (
            baseline_router_for_choice(baseline_choice, llm_router, semantic_failover_router)
            if manual_memory_mode
            else manual_baseline_router_for_choice(baseline_choice)
        )
        result = run_query(our_router, agents, baseline_router, query_input)
        active_manual_fault = manual_faulted_agent_id is not None
        manual_fault_matches_query = expected_agent == manual_faulted_agent_id if manual_faulted_agent_id else False
        title, detail = outcome_summary(
            result["query_type"],
            result["selected_agent"],
            result["status"],
            active_manual_fault and manual_fault_matches_query,
            manual_faulted_agent_id,
        )
        avoided_failed_agent = active_manual_fault and manual_fault_matches_query and result["selected_agent"] != manual_faulted_agent_id
        st.session_state.event_log = append_demo_event(
            st.session_state.event_log,
            {
                "Query": query_input[:60],
                "Type": result["query_type"],
                "Selected": AGENT_LABELS[result["selected_agent"]],
                "Heartbeat": result["status"],
                "Avoided failed agent": "YES" if avoided_failed_agent else ("NO" if manual_fault_matches_query and active_manual_fault else "N/A"),
            },
        )

        st.success(title)
        st.caption(detail)
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        with metric_col1:
            st.metric("Selected agent", AGENT_LABELS[result["selected_agent"]])
        with metric_col2:
            st.metric("Heartbeat", result["status"])
        with metric_col3:
            reward_val = result['reward']
            st.metric("Pheromone update", f"{reward_val:+.2f}", delta=f"{reward_val:+.2f}", delta_color="normal" if reward_val >= 0 else "inverse")
        with metric_col4:
            st.metric("Baseline heartbeat", result["baseline_status"])

        compare_panel1, compare_panel2 = st.columns(2)
        with compare_panel1:
            st.markdown(f"### {active_router_name}")
            render_agent_flow(result["selected_agent"], active_router_name, manual_faulted_agent_id if manual_fault_matches_query else None)
            st.code(str(result["prediction"]))
        with compare_panel2:
            st.markdown(f"### {baseline_display_name(baseline_choice)}")
            render_agent_flow(result["baseline_agent"], baseline_display_name(baseline_choice), manual_faulted_agent_id if manual_fault_matches_query else None)
            st.code(str(result["baseline_prediction"]))

        detail_tab1, detail_tab2 = st.tabs(["Routing Comparison", "Interpretation"])
        with detail_tab1:
            latency_delta = (result["baseline_latency"] - result["routing_latency"]) * 1000
            compare_metrics1, compare_metrics2 = st.columns(2)
            with compare_metrics1:
                st.metric("Our route", AGENT_LABELS[result["selected_agent"]])
                st.metric("Our routing latency", f"{result['routing_latency'] * 1000:.2f} ms")
            with compare_metrics2:
                st.metric("Baseline route", AGENT_LABELS.get(result["baseline_agent"], result["baseline_agent"]))
                st.metric("Baseline routing latency", f"{result['baseline_latency'] * 1000:.2f} ms", delta=f"{latency_delta:+.1f} ms vs. ours", delta_color="inverse")
        with detail_tab2:
            st.info("Use this tab for individual examples. The stronger, defensible claim belongs to the fault comparison tab: adaptation after failure and post-fault service continuity.")

with reviewer_tab:
    st.subheader("Reviewer Mode")
    st.caption("Mechanism details live here so the main demo stays focused on the adaptive behavior.")

    with st.expander("Research Questions Exposed by This Demo", expanded=True):
        st.markdown(
            "This demo is not only a system showcase. It also exposes concrete research questions:\n"
            "1. **Failure vs. difficulty:** how can a router distinguish true agent failure from low competence on difficult queries under cheap feedback?\n"
            "2. **Adaptive trust under uncertainty:** how should routing confidence and negative feedback be accumulated in sparse, noisy, non-stationary environments?\n"
            "3. **Agent churn and recovery:** how should routing memory evolve when tools fail, recover, or change over time?\n"
            "4. **Hybrid semantic-environmental routing:** what is the right combination of semantic priors and online execution feedback in adaptive multi-agent systems?"
        )

    if st.session_state.story_history:
        with st.expander("Raw fault-comparison event log", expanded=True):
            st.dataframe(pd.DataFrame(st.session_state.story_history), width="stretch", hide_index=True)

    active_router = active_router_for_choice(router_choice, stig_router, fast_router)
    if not active_router.memory:
        st.info("No pheromone tracks yet. Run the story or a manual query first.")
    else:
        active_idx = -1
        for idx, memory in enumerate(active_router.memory):
            if memory.get("last_step") == active_router.global_step:
                active_idx = idx
                break

        if active_idx != -1:
            st.markdown(f"**Active cluster:** `#{active_idx}`")
            pheromones = active_router.memory[active_idx]["pheromones"]
            chart_data = pd.DataFrame({
                "Agent": [AGENT_LABELS.get(agent_id, agent_id) for agent_id in pheromones.keys()],
                "Pheromone Level": list(pheromones.values()),
            })
            st.bar_chart(chart_data.set_index("Agent"), height=240)

        diag_col1, diag_col2 = st.columns(2)
        with diag_col1:
            st.markdown("**Recent manual events**")
            if st.session_state.event_log:
                st.dataframe(pd.DataFrame(st.session_state.event_log), width="stretch", hide_index=True)
            else:
                st.caption("No manual events yet.")
        with diag_col2:
            st.markdown("**Cluster table**")
            memory_rows = []
            for idx, memory in enumerate(active_router.memory):
                row = {"Cluster": f"#{idx} {'(Active)' if idx == active_idx else ''}"}
                row["Steps ago"] = active_router.global_step - memory["last_step"]
                for agent_id, score in memory["pheromones"].items():
                    row[AGENT_LABELS.get(agent_id, agent_id)] = round(score, 3)
                memory_rows.append(row)
            st.dataframe(pd.DataFrame(memory_rows), width="stretch", hide_index=True)
