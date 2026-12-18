import os
import json
import glob
import logging
import re
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleFilter:
    def __init__(self, data_dir="data", index_path=Path(__file__).parent / "metadata_index.json"):
        self.data_dir = Path(data_dir)
        self.index_path = Path(index_path)
        self.metadata = []
        self._load_index()

    def _load_index(self):
        """Load or build a lightweight index of all papers."""
        if self.index_path.exists():
            logger.info(f"Loading metadata index from {self.index_path}...")
            with open(self.index_path, 'r') as f:
                self.metadata = json.load(f)
        else:
            self.build_index()

    def build_index(self):
        """Scan data directory and build a flat metadata index."""
        logger.info(f"Building metadata index from {self.data_dir}...")
        files = glob.glob(str(self.data_dir / "*.json"))
        
        index_data = []
        for f in files:
            try:
                with open(f, 'r') as fh:
                    data = json.load(fh)
                    index_data.append({
                        "id": data.get("id"),
                        "title": data.get("title", "").lower(),
                        "cited_by_count": data.get("cited_by_count", 0),
                        "topics": [t.get("display_name", "").lower() for t in data.get("topics", [])],
                        "publication_year": data.get("publication_year")
                    })
            except Exception as e:
                continue
        
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, 'w') as f:
            json.dump(index_data, f)
        
        self.metadata = index_data
        logger.info(f"Index built with {len(self.metadata)} records.")

    def get_keywords(self, prompt):
        stop_words = {'a', 'an', 'the', 'is', 'are', 'in', 'on', 'at', 'for', 'to', 'with', 'what', 'how', 'why'}
        words = re.findall(r'\w+', prompt.lower())
        return [w for w in words if w not in stop_words and len(w) > 2]

    def filter_papers(self, query, top_n=50):
        keywords = self.get_keywords(query)
        scored_papers = []
        
        for paper in self.metadata:
            score = 0
            title = paper["title"]
            topics = paper["topics"]
            
            # Approach 2: Keyword Title Match
            title_matches = sum(1 for kw in keywords if kw in title)
            score += title_matches * 10
            
            # Approach 3: Topic Match
            topic_matches = sum(1 for kw in keywords if any(kw in t for t in topics))
            score += topic_matches * 5
            
            # Citation Boost
            score += (paper["cited_by_count"] / 1000) 
            
            if score > 0:
                scored_papers.append((score, paper))
        
        scored_papers.sort(key=lambda x: x[0], reverse=True)
        results = [p for s, p in scored_papers[:top_n]]
        
        if len(results) < top_n:
            remaining = top_n - len(results)
            all_sorted = sorted(self.metadata, key=lambda x: x["cited_by_count"], reverse=True)
            for p in all_sorted:
                if p["id"] not in [r["id"] for r in results]:
                    results.append(p)
                    remaining -= 1
                if remaining == 0:
                    break
                    
        return results
