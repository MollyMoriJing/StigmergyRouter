import time
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer

class SummarizeAgent:
    def __init__(self):
        self.name = "Agent_C_Summarize"
        self.degraded = False
        
    def process(self, query: str):
        if self.degraded:
            time.sleep(2.0)
            return "TIMEOUT_ERROR", 2.0
            
        start_time = time.perf_counter()
        
        # Handle both formats:
        # - Raw article text (new unbiased format)
        # - "Summarize the following article:\n..." (legacy format from demo UI)
        text = query
        for prefix in ["Summarize the following article:\n",
                        "Summarize the following article: ",
                        "Summarize this:\n"]:
            if text.startswith(prefix):
                text = text[len(prefix):]
                break
        
        try:
            # Real Extractive Summarization using Sumy (LSA)
            parser = PlaintextParser.from_string(text, Tokenizer("english"))
            summarizer = LsaSummarizer()
            summary_sentences = summarizer(parser.document, 2)
            result = " ".join([str(s) for s in summary_sentences])
            if not result.strip():
                result = text[:200]  # Fallback for very short texts
        except Exception as e:
            result = str(e)
            
        latency = time.perf_counter() - start_time
        return result, latency

# For testing
if __name__ == "__main__":
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt_tab')
        nltk.download('punkt')
        
    agent = SummarizeAgent()
    res, lat = agent.process("This is a test document. It contains multiple sentences. We want to see if the summarizer will pick the most important one. Information theory suggests entropy is key.")
    print(res, lat)
