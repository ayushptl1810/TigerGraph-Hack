"""One-time indexing: embed every paper JSON and store it in a local Qdrant collection."""
import glob
import json
import logging
from pathlib import Path

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from services.gpu import free_gpu_cache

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
_ENCODE_BATCH = 16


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


def _point(point_id: int, paper: dict, dense_vec, sparse_vec) -> models.PointStruct:
    abstract = _reconstruct_abstract(paper.get("abstract_inverted_index") or {})
    topics = [t.get("display_name", "") for t in (paper.get("topics") or [])]
    keywords = [k.get("display_name", "") for k in (paper.get("keywords") or [])]
    best_oa = paper.get("best_oa_location") or {}
    return models.PointStruct(
        id=point_id,
        vector={
            "dense": dense_vec.tolist(),
            "sparse": models.SparseVector(
                indices=sparse_vec.indices.tolist(),
                values=sparse_vec.values.tolist(),
            ),
        },
        payload={
            "paper_id": paper.get("id"),
            "title": paper.get("title", ""),
            "abstract": abstract,  # Full abstract — NO truncation
            "year": paper.get("publication_year"),
            "cited_by_count": paper.get("cited_by_count", 0),
            "topics": topics[:10],
            "keywords": keywords[:10],
            "doi": paper.get("doi"),
            "pdf_url": best_oa.get("pdf_url"),
            "landing_page_url": best_oa.get("landing_page_url"),
        },
    )


def _index_batch(client, files, start, batch_size, dense_model, sparse_model) -> None:
    end = min(start + batch_size, len(files))
    logger.info(f"Processing batch: {start} to {end}...")
    ids, papers, texts = [], [], []

    for offset, fpath in enumerate(files[start:end]):
        try:
            with open(fpath) as f:
                data = json.load(f)
        except Exception as e:
            logger.error(f"Error reading {fpath}: {e}")
            continue
        ids.append(start + offset)  # file position, so a skipped file never shifts later ids
        papers.append(data)
        texts.append(_doc_text(data))

    if not texts:
        return

    # Small encode batches: bge-large on MPS ran out of memory at 64 alongside other apps.
    dense_vecs = dense_model.encode(
        texts, batch_size=_ENCODE_BATCH, normalize_embeddings=True, show_progress_bar=False
    )
    sparse_vecs = list(sparse_model.embed(texts))
    client.upsert(
        collection_name=COLLECTION,
        points=[_point(i, p, dv, sv) for i, p, dv, sv in zip(ids, papers, dense_vecs, sparse_vecs)],
    )
    free_gpu_cache()
    logger.info(f"  DONE: batch {start}-{end}")


def build_index(
    data_dir: str = _DEFAULT_DATA_DIR,
    storage_path: str = _DEFAULT_STORAGE_PATH,
    batch_size: int = 128,
    dense_model=None,
    sparse_model=None,
) -> None:
    """Index every paper JSON in data_dir; safe to rerun and to resume after an interruption.

    A point's id is its file's position in sorted(data_dir), so unreadable files never shift
    ids. A batch counts as done when its first id exists (batches are upserted atomically).
    `dense_model` / `sparse_model` default to the real models, loaded only if work remains.
    """
    client = QdrantClient(path=storage_path)
    try:
        files = sorted(glob.glob(str(Path(data_dir) / "*.json")))

        if COLLECTION not in {c.name for c in client.get_collections().collections}:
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
            # Serves graph-filtered dense search (paper_id IN neighbours) on a server-mode Qdrant.
            client.create_payload_index(
                COLLECTION, field_name="paper_id", field_schema=models.PayloadSchemaType.KEYWORD
            )

        pending = [
            s for s in range(0, len(files), batch_size)
            if not client.retrieve(COLLECTION, ids=[s], with_payload=False, with_vectors=False)
        ]
        if not pending:
            n = client.count(COLLECTION).count
            logger.info(f"Collection '{COLLECTION}' complete with {n} vectors — skipping model load.")
            return

        if dense_model is None:
            logger.info(f"Loading dense model: {DENSE_MODEL}")
            dense_model = SentenceTransformer(DENSE_MODEL)
        if sparse_model is None:
            logger.info(f"Loading sparse model: {SPARSE_MODEL}...")
            sparse_model = SparseTextEmbedding(SPARSE_MODEL, providers=["CPUExecutionProvider"])

        logger.info(f"{len(files)} papers in {data_dir}; {len(pending)} batch(es) to index.")
        for start in pending:
            _index_batch(client, files, start, batch_size, dense_model, sparse_model)

        logger.info(f"Indexing complete — {client.count(COLLECTION).count} vectors in '{COLLECTION}'.")
    finally:
        client.close()


if __name__ == "__main__":
    build_index()
