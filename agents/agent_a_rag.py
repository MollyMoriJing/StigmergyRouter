import time
from sentence_transformers import SentenceTransformer, util

class RAGAgent:
    _shared_model = None

    def __init__(self):
        self.name = "Agent_A_RAG"
        self.degraded = False
        # Use a very lightweight model for local CPU inference
        try:
            if RAGAgent._shared_model is None:
                RAGAgent._shared_model = SentenceTransformer('all-MiniLM-L6-v2')
            self.model = RAGAgent._shared_model
        except Exception:
            # Fallback if download fails or no internet
            print("WARNING: Could not load MiniLM. Falling back to simple Jaccard RAG.")
            self.model = None

    def process(self, query: str, context: list = None):
        if self.degraded:
            time.sleep(2.0)
            return "TIMEOUT_ERROR", 2.0
            
        start_time = time.perf_counter()
        
        # Real RAG Execution
        if not context:
            result = "No context provided"
        elif self.model:
            # Dense Retrieval
            query_emb = self.model.encode(query, convert_to_tensor=True)
            # context is a list of sentences or paragraphs
            # HotpotQA context format: list of [title, list_of_sentences]
            corpus = []
            for item in context:
                # item is [title, [sent1, sent2...]]
                if isinstance(item, list) and len(item) == 2:
                    corpus.extend(item[1])
                elif isinstance(item, str):
                    corpus.append(item)
                    
            if not corpus:
                result = "Empty corpus"
            else:
                corpus_embs = self.model.encode(corpus, convert_to_tensor=True)
                cosine_scores = util.cos_sim(query_emb, corpus_embs)[0]
                best_idx = int(cosine_scores.argmax())
                result = corpus[best_idx]
        else:
            # Sparse Retrieval Fallback (Jaccard)
            corpus = []
            for item in context:
                if isinstance(item, list) and len(item) == 2:
                    corpus.extend(item[1])
                elif isinstance(item, str):
                    corpus.append(item)
                    
            if not corpus:
                result = "Empty corpus"
            else:
                q_words = set(query.lower().split())
                best_score = -1
                best_match = ""
                for doc in corpus:
                    d_words = set(doc.lower().split())
                    score = len(q_words.intersection(d_words)) / max(1, len(q_words.union(d_words)))
                    if score > best_score:
                        best_score = score
                        best_match = doc
                result = best_match

        latency = time.perf_counter() - start_time
        return result, latency

# For testing
if __name__ == "__main__":
    agent = RAGAgent()
    query = "Where is the Eiffel Tower?"
    context = [["Paris Info", ["The Eiffel Tower is located in Paris, France.", "It was built in 1889."]],
               ["London Info", ["The Big Ben is in London.", "London is big."]]]
    res, lat = agent.process(query, context)
    print("Result:", res)
    print("Latency:", lat)
