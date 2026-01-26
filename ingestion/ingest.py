import os
import pickle
import uuid
from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from rank_bm25 import BM25Okapi
from google.genai import types

from ingestion.chunker import ContractChunker
from ingestion.metadata_extractor import attach_metadata

load_dotenv()

client_genai = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "cuad_contracts")
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 3072
BM25_INDEX_PATH = "bm25_index.pkl"


def get_embedding(text: str) -> list[float]:
    result = client_genai.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
    )
    return result.embeddings[0].values


def setup_qdrant(client: QdrantClient):
    existing = [c.name for c in client.get_collections().collections]
    if QDRANT_COLLECTION not in existing:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)
        )
        print(f"Created collection: {QDRANT_COLLECTION}")
    else:
        print(f"Collection already exists: {QDRANT_COLLECTION}")


def ingest_document(file_path: str, client: QdrantClient) -> list[dict]:
    print(f"\nProcessing: {file_path}")
    text = open(file_path, "r", errors="ignore").read()

    chunker = ContractChunker()
    chunks = chunker.chunk_document(text)
    enriched = attach_metadata(chunks, file_path)

    points = []
    for chunk in enriched:
        point_id = str(uuid.uuid4())
        embedding = get_embedding(chunk["text"])
        chunk["qdrant_id"] = point_id

        points.append(PointStruct(
            id=point_id,
            vector=embedding,
            payload={
                "text": chunk["text"],
                "document_name": chunk["document_name"],
                "section_title": chunk["section_title"],
                "page_number": chunk["page_number"],
                "clause_type": chunk["clause_type"],
                "chunk_index": chunk["chunk_index"],
            }
        ))

    client.upsert(collection_name=QDRANT_COLLECTION, points=points)
    print(f"  Upserted {len(points)} chunks into Qdrant")
    return enriched


def build_bm25_index(all_chunks: list[dict]):
    corpus = [chunk["text"].lower().split() for chunk in all_chunks]
    bm25 = BM25Okapi(corpus)

    index_data = {
        "bm25": bm25,
        "id_map": {i: chunk["qdrant_id"] for i, chunk in enumerate(all_chunks)}
    }

    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(index_data, f)

    print(f"\nBM25 index saved to {BM25_INDEX_PATH} with {len(corpus)} entries")


def run(contract_paths: list[str]):
    client = QdrantClient(url=QDRANT_URL)
    setup_qdrant(client)

    all_chunks = []
    for path in contract_paths:
        chunks = ingest_document(path, client)
        all_chunks.extend(chunks)

    build_bm25_index(all_chunks)

    print(f"\nDone. Total chunks ingested: {len(all_chunks)}")
    print("Sample chunk metadata:")
    for key, val in all_chunks[0].items():
        if key != "text":
            print(f"  {key}: {val}")


if __name__ == "__main__":
    # Point this at 2-3 contract .txt files to test
    contracts = [
        "data/2ThemartComInc_19990826_10-12G_EX-10.10_6700288_EX-10.10_Co-Branding Agreement_ Agency Agreement.txt",
        "data/ABILITYINC_06_15_2020-EX-4.25-SERVICES_AGREEMENT.txt",
    ]
    run(contracts)