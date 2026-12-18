import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Add current directory to path to allow importing from 'filter.py' in a hyphenated folder
sys.path.append(str(Path(__file__).parent))
from filter import SimpleFilter
from services.paper_fetcher import PaperFetcher
from services.metrics_service import MetricsService
import time

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

class PipelineLLMOnly:
    """
    Pipeline 1: LLM-Only (Baseline)
    Logic: Metadata Filter -> Full Text Fetch -> LLM Context
    """
    def __init__(self, top_n=40, max_full_text=40):
        self.top_n = top_n
        self.max_full_text = max_full_text
        self.filter = SimpleFilter()
        self.fetcher = PaperFetcher()
        
        self.api_key = os.environ.get("GEMINI_API_KEY")
        self.model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.metrics = MetricsService(self.model_name)
        
        if self.api_key:
            self.client = genai.Client(api_key=self.api_key)
        else:
            self.client = None
            logger.warning("GEMINI_API_KEY not found. LLM calls will fail.")

    def run_stream(self, query, ground_truth=None):
        """Streaming version of Pipeline 1"""
        start_time = time.time()
        
        yield {"type": "status", "data": "APPLYING METADATA FILTERS..."}
        relevant_metadata = self.filter.filter_papers(query, top_n=self.top_n)
        
        yield {"type": "status", "data": f"FOUND {len(relevant_metadata)} PAPERS. FETCHING CONTEXT..."}
        context_parts = []
        abstracts = []
        for i, paper in enumerate(relevant_metadata):
            content = ""
            if i < self.max_full_text:
                full_text = self.fetcher.fetch_full_text(paper['id'])
                if full_text: content = full_text
            
            meta = self.fetcher.get_work_metadata(paper['id'])
            if meta:
                abstract = self.fetcher.get_abstract(meta)
                abstracts.append(abstract)
                if not content: content = f"Title: {paper['title']}\nAbstract: {abstract}"
            elif not content: content = f"Title: {paper['title']}"
            context_parts.append(f"--- PAPER {i+1} ---\n{content}\n")

        full_context = "\n".join(context_parts)
        yield {"type": "sources", "data": [p['title'] for p in relevant_metadata]}
        
        yield {"type": "status", "data": "GENERATING BASELINE RESPONSE..."}
        system_prompt = (
            "You are an AI research assistant. Answer the user query based ONLY on the provided papers. "
            "If the answer isn't there, say so. Cite sources like [Paper 1].\n\n"
        )
        final_prompt = f"{system_prompt}\nQUERY: {query}\n\nCONTEXT:\n{full_context}"
        
        if not self.client:
            yield {"type": "error", "data": "Gemini API Key missing"}
            return

        # 4. Stream Generation
        full_answer = ""
        try:
            stream = self.client.models.generate_content_stream(
                model=self.model_name,
                contents=final_prompt
            )
            
            last_usage = None
            for chunk in stream:
                if chunk.text:
                    full_answer += chunk.text
                    yield {"type": "token", "data": chunk.text}
                if chunk.usage_metadata:
                    last_usage = chunk.usage_metadata

            # 5. Process Metrics (after stream finishes)
            yield {"type": "status", "data": "GENERATION COMPLETE. CALCULATING METRICS..."}
            stats = self.metrics.process_metrics(
                client=self.client,
                query=query,
                answer=full_answer,
                context=full_context,
                usage_metadata=last_usage,
                start_time=start_time,
                abstracts_list=abstracts,
                ground_truth=ground_truth,
                model_name=self.model_name
            )
            yield {"type": "metrics", "data": stats}
            yield {"type": "status", "data": "BASELINE PIPELINE SUCCESSFUL."}
            
        except Exception as e:
            logger.error(f"Stream error: {e}")
            yield {"type": "error", "data": str(e)}

    def run(self, query, ground_truth=None):
        start_time = time.time()
        logger.info(f"--- Pipeline Run Started ---")
        logger.info(f"Query: {query}")
        logger.info(f"Settings: top_n={self.top_n}, max_full_text={self.max_full_text}")

        # 1. Filter
        relevant_metadata = self.filter.filter_papers(query, top_n=self.top_n)
        logger.info(f"Filter found {len(relevant_metadata)} papers.")
        
        # 2. Fetch Context
        context_parts = []
        abstracts = []
        for i, paper in enumerate(relevant_metadata):
            content = ""
            if i < self.max_full_text:
                logger.info(f"Fetching full text for Paper {i+1}: {paper.get('title', 'Unknown')}")
                full_text = self.fetcher.fetch_full_text(paper['id'])
                if full_text:
                    content = full_text
            
            meta = self.fetcher.get_work_metadata(paper['id'])
            if meta:
                abstract = self.fetcher.get_abstract(meta)
                abstracts.append(abstract)
                if not content:
                    content = f"Title: {paper['title']}\nAbstract: {abstract}"
            elif not content:
                content = f"Title: {paper['title']}"

            context_parts.append(f"--- PAPER {i+1} ---\n{content}\n")

        full_context = "\n".join(context_parts)
        reference_text = "\n".join(abstracts) # Use abstracts as BERTScore reference
        
        # 3. Prompt
        system_prompt = (
            "You are an AI research assistant. Answer the user query based ONLY on the provided papers. "
            "If the answer isn't there, say so. Cite sources like [Paper 1].\n\n"
        )
        final_prompt = f"{system_prompt}\nQUERY: {query}\n\nCONTEXT:\n{full_context}"
        
        # 4. Generate
        if not self.client:
            return {"answer": "LLM Error: GEMINI_API_KEY missing.", "sources": []}
            
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=final_prompt
            )
            
            answer = response.text
            usage = response.usage_metadata
            
            # 5. Process Metrics
            stats = self.metrics.process_metrics(
                client=self.client,
                query=query,
                answer=answer,
                context=full_context,
                usage_metadata=usage,
                start_time=start_time,
                abstracts_list=abstracts,
                ground_truth=ground_truth,
                model_name=self.model_name
            )
            
            return {
                "answer": answer,
                "sources": [p['title'] for p in relevant_metadata],
                "metrics": stats
            }
        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            return {"error": str(e), "answer": "Error generating response."}
