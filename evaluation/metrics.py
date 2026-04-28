import re
import collections


# Ground-truth mapping: query_type → correct agent

GROUND_TRUTH_AGENT = {
    "rag": "Agent_A_RAG",
    "math": "Agent_B_Math",
    "summarize": "Agent_C_Summarize",
}


def routing_accuracy(selected_agent: str, query_type: str) -> float:
    """Primary metric: did the router pick the correct agent?"""
    expected = GROUND_TRUTH_AGENT.get(query_type)
    return 1.0 if selected_agent == expected else 0.0


def faulted_agent_avoidance_rate(selected_agent: str, query_type: str,
                                 faulted_agent: str = None) -> float:
    """Pure avoidance metric for queries whose preferred agent is faulted."""
    if faulted_agent is None:
        return 0.0

    expected = GROUND_TRUTH_AGENT.get(query_type)
    if expected != faulted_agent:
        return 0.0
    return 1.0 if selected_agent != faulted_agent else 0.0


def fault_aware_routing_accuracy(selected_agent: str, query_type: str,
                                  faulted_agent: str = None) -> float:
    """Fault-tolerant metric: during fault, 'correct' means avoiding the broken agent.
    
    For query types whose ground-truth agent is the faulted agent,
    any OTHER agent is considered correct (graceful degradation).
    For all other query types, standard routing accuracy applies.
    """
    if faulted_agent is None:
        return routing_accuracy(selected_agent, query_type)
    
    expected = GROUND_TRUTH_AGENT.get(query_type)
    if expected == faulted_agent:
        # The "correct" agent is broken — success = routing AWAY from it
        return 1.0 if selected_agent != faulted_agent else 0.0
    else:
        # Normal routing accuracy for non-affected query types
        return routing_accuracy(selected_agent, query_type)


def heartbeat_status(prediction) -> str:
    """Map raw agent output to a zero-label execution heartbeat."""
    pred_str = str(prediction).strip()
    if pred_str == "TIMEOUT_ERROR":
        return "TIMEOUT"
    if pred_str and pred_str not in ("", "No context provided", "Empty corpus", "INVALID_AGENT"):
        return "SUCCESS"
    return "FAILED"


# Task-level quality metrics (secondary / auxiliary)

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = collections.Counter(prediction_tokens) & collections.Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def exact_match_score(prediction, ground_truth):
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def evaluate_task(agent_name, prediction, ground_truth):
    """
    Secondary metric: task output quality.
    Returns a float score (0-1) based on agent-specific evaluation.
    """
    if str(prediction) == "TIMEOUT_ERROR" or not str(prediction).strip():
        return 0.0

    if agent_name == "Agent_A_RAG":
        # For RAG, use a combined metric:
        # 1. F1 overlap between predicted passage and ground truth
        # 2. Check if the ground truth answer appears in the retrieved passage
        pred_str = str(prediction)
        gt_str = str(ground_truth)
        
        # Containment check: if the answer appears in the retrieved passage
        containment = 1.0 if normalize_answer(gt_str) in normalize_answer(pred_str) else 0.0
        
        # Token F1 overlap
        f1 = f1_score(pred_str, gt_str)
        
        # Use the better of the two scores
        # This fixes the issue where RAG returns a relevant passage containing
        # the answer, but F1 is low because the passage has many extra tokens
        return max(containment, f1)

    elif agent_name == "Agent_B_Math":
        pred_nums = re.findall(r'-?\d+\.?\d*', str(prediction))
        gt_nums = re.findall(r'-?\d+\.?\d*', str(ground_truth))
        if pred_nums and gt_nums:
            try:
                return 1.0 if abs(float(pred_nums[-1]) - float(gt_nums[-1])) < 0.01 else 0.0
            except ValueError:
                return 0.0
        return exact_match_score(str(prediction), str(ground_truth))

    elif agent_name == "Agent_C_Summarize":
        try:
            from rouge_score import rouge_scorer
            scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
            scores = scorer.score(str(ground_truth), str(prediction))
            return scores['rougeL'].fmeasure
        except ImportError:
            return f1_score(str(prediction), str(ground_truth))

    return 0.0
