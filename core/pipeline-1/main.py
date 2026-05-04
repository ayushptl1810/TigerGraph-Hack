import os
import logging
from pathlib import Path
from dotenv import load_dotenv
import google.generativeai as genai

from core.pipeline_1.filter import SimpleFilter
from services.paper_fetcher import PaperFetcher

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class Pipeline1:
    """
    LLM-Only Pipeline (Worst-Case Baseline)
    Strategy: Metadata Filter (Approach 2+3) -> Full Text Extraction -> LLM Context
    """
    def __init__(self, top_n=20, max_full_text=5):
        self.top_n = top_n
        self.max_full_text = max_full_text
        self.filter = SimpleFilter()
        self.fetcher = PaperFetcher()
        
        # Configure Gemini
        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel('gemini-1.5-flash')
        else:
            logger.warning("GEMINI_API_KEY not found. LLM calls will fail.")
            self.model = None

    def run(self, query):
        logger.info(f"Running Pipeline-1 for query: {query}")
        
        # 1. Filter papers based on metadata (Approaches 2+3)
        relevant_metadata = self.filter.filter_papers(query, top_n=self.top_n)
        
        # 2. Fetch actual content for the top candidates
        # We limit full text fetching because it takes time (Baseline is slow but foolproof)
        context_parts = []
        
        for i, paper in enumerate(relevant_metadata):
            logger.info(f"Processing candidate {i+1}/{self.top_n}: {paper['title']}")
            
            content = ""
            # Fetch full text for the very top candidates
            if i < self.max_full_text:
                full_text = self.fetcher.fetch_full_text(paper['id'])
                if full_text:
                    content = full_text
            
            # If full text fetch failed or we are past max_full_text, use title/abstract
            if not content:
                # We try to get metadata for abstract
                meta = self.fetcher.get_work_metadata(paper['id'])
                if meta:
                    abstract = self.fetcher.get_abstract(meta)
                    content = f"Title: {paper['title']}\nAbstract: {abstract}"
                else:
                    content = f"Title: {paper['title']} (No abstract available)"

            context_parts.append(f"--- PAPER {i+1} ---\n{content}\n")

        full_context = "\n".join(context_parts)
        
        # 3. Construct the Prompt
        system_prompt = (
            "You are an AI research assistant. Below is a collection of research paper excerpts "
            "relevant to a user's query. Answer the query based ONLY on the provided information. "
            "If the information is not sufficient, say so. Provide citations like [Paper 1], [Paper 2].\n\n"
        )
        
        final_prompt = f"{system_prompt}\nUSER QUERY: {query}\n\nRESEARCH CONTEXT:\n{full_context}"
        
        # 4. Call LLM
        if not self.model:
            return {"error": "LLM not configured", "context_preview": full_context[:500]}
            
        try:
            logger.info("Calling Gemini...")
            response = self.model.generate_content(final_prompt)
            return {
                "answer": response.text,
                "sources_used": [p['title'] for p in relevant_metadata],
                "context_length_chars": len(full_context)
            }
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return {"error": str(e), "context_preview": full_context[:500]}

if __name__ == "__main__":
    pipeline = Pipeline1(top_n=5, max_full_text=2)
    query = "How is reinforcement learning used in large language models?"
    result = pipeline.run(query)
    
    if "answer" in result:
        print("\n--- Pipeline 1 Response ---")
        print(result["answer"])
    else:
        print(f"\nPipeline failed: {result.get('error')}")
