"""One-time indexing: embed 15k papers and store in local Qdrant collection."""
import glob
import json
import logging
from pathlib import Path

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parents[2]
_DEFAULT_DATA_DIR = str(_PROJECT_ROOT / "data")
_DEFAULT_STORAGE_PATH = str(Path(__file__).parent / "qdrant_storage")

COLLECTION = "papers"
DENSE_MODEL = "BAAI/bge-large-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
DENSE_DIM = 1024


def _reconstruct_abstract(inverted: dict) -> str:
    if not inverted:
        return ""
    max_idx = max((max(v) for v in inverted.values() if v), default=0)
    words = [""] * (max_idx + 1)
    for word, idxs in inverted.items():
        for i in idxs:
            words[i] = word
    return " ".join(words).strip()


def _doc_text(paper: dict) -> str:
    title = paper.get("title") or ""
    abstract = _reconstruct_abstract(paper.get("abstract_inverted_index") or {})
    return f"Title: {title}\n\nAbstract: {abstract}"


def build_index(
    data_dir: str = _DEFAULT_DATA_DIR,
    storage_path: str = _DEFAULT_STORAGE_PATH,
    batch_size: int = 128,
) -> None:
    client = QdrantClient(path=storage_path)

    existing = {c.name for c in client.get_collections().collections}
    if COLLECTION in existing:
        n = client.count(COLLECTION).count
        logger.info(f"Collection '{COLLECTION}' exists with {n} vectors — skipping model load and indexing.")
        return

    logger.info(f"Loading dense model: {DENSE_MODEL}")
    dense_model = SentenceTransformer(DENSE_MODEL)

    logger.info(f"Loading sparse model: {SPARSE_MODEL}...")
    sparse_model = SparseTextEmbedding(SPARSE_MODEL, providers=["CPUExecutionProvider"])
    logger.info("Sparse model loaded.")

    logger.info(f"Creating collection '{COLLECTION}' in Qdrant...")
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    logger.info(f"Collection '{COLLECTION}' created.")

    files = sorted(glob.glob(str(Path(data_dir) / "*.json")))
    logger.info(f"Found {len(files)} papers in {data_dir}. Starting indexing...")

    for start in range(0, len(files), batch_size):
        end = min(start + batch_size, len(files))
        logger.info(f"Processing batch: {start} to {end}...")
        batch = files[start : end]
        papers, texts = [], []

        for fpath in batch:
            try:
                with open(fpath) as f:
                    data = json.load(f)
                papers.append(data)
                texts.append(_doc_text(data))
            except Exception as e:
                logger.error(f"Error reading {fpath}: {e}")
                continue

        if not texts:
            continue

        logger.info(f"  Encoding {len(texts)} dense vectors...")
        dense_vecs = dense_model.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
        
        logger.info(f"  Encoding {len(texts)} sparse vectors...")
        sparse_vecs = list(sparse_model.embed(texts))

        logger.info(f"  Upserting {len(texts)} points to Qdrant...")
        points = []
        for i, (paper, dv, sv) in enumerate(zip(papers, dense_vecs, sparse_vecs)):
            abstract = _reconstruct_abstract(paper.get("abstract_inverted_index") or {})
            topics = [t.get("display_name", "") for t in (paper.get("topics") or [])]
            keywords = [k.get("display_name", "") for k in (paper.get("keywords") or [])]

            # Extract full-text access URLs from OpenAlex metadata
            best_oa = paper.get("best_oa_location") or {}
            pdf_url = best_oa.get("pdf_url")
            landing_page_url = best_oa.get("landing_page_url")

            points.append(
                models.PointStruct(
                    id=start + i,
                    vector={
                        "dense": dv.tolist(),
                        "sparse": models.SparseVector(
                            indices=sv.indices.tolist(),
                            values=sv.values.tolist(),
                        ),
                    },
                    payload={
                        "paper_id": paper.get("id"),
                        "title": paper.get("title", ""),
                        "abstract": abstract,              # Full abstract — NO truncation
                        "year": paper.get("publication_year"),
                        "cited_by_count": paper.get("cited_by_count", 0),
                        "topics": topics[:10],              # More topic coverage
                        "keywords": keywords[:10],          # New: keyword metadata
                        "doi": paper.get("doi"),
                        "pdf_url": pdf_url,                 # New: full-text access URL
                        "landing_page_url": landing_page_url,  # New: landing page URL
                    },
                )
            )

        client.upsert(collection_name=COLLECTION, points=points)
        logger.info(f"  DONE: Indexed {start + len(points)}/{len(files)}")

    n = client.count(COLLECTION).count
    logger.info(f"Indexing complete — {n} vectors in '{COLLECTION}'.")


if __name__ == "__main__":
    build_index()
