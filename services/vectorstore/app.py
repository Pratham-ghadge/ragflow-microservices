import logging
import os
import uuid
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, PayloadSchemaType

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG Qdrant Vector Database Service")

# ── Qdrant Connection Setup ──────────────────────────────────────────
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

COLLECTION_NAME = "rag_documents_v2"
DEFAULT_RELEVANCE_THRESHOLD = 0.25

logger.info("Connecting to Qdrant database: %s", QDRANT_URL)
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

def ensure_collection_exists():
    """Ensure the shared Qdrant collection is created with 384 dimensions (MiniLM-L6-v2) and payload indexes."""
    try:
        if not client.collection_exists(COLLECTION_NAME):
            logger.info("Creating shared Qdrant collection '%s'...", COLLECTION_NAME)
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=384,
                    distance=Distance.COSINE
                )
            )
        
        # Ensure the payload index exists (Qdrant ignores this safely if it already exists)
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="session_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        logger.info("Ensured payload index for 'session_id' exists")
    except Exception as e:
        logger.error("Failed to initialize Qdrant collection: %s", e)

# Run initial setup
ensure_collection_exists()

# ── Pydantic Request Models ──────────────────────────────────────────
class ChunkInsertItem(BaseModel):
    page_content: str
    metadata: Dict[str, Any]
    embedding: List[float]

class InsertRequest(BaseModel):
    session_id: str
    chunks: List[ChunkInsertItem]

class QueryRequest(BaseModel):
    session_id: str
    query_embedding: List[float]
    top_k: int = 5
    similarity_threshold: Optional[float] = None

# ── Endpoints ────────────────────────────────────────────────────────
@app.post("/vectors")
def add_vectors(req: InsertRequest):
    """Insert vectors and metadata chunks tagged with session_id into shared Qdrant collection."""
    if not req.chunks:
        return {"message": "No chunks provided"}
    
    try:
        ensure_collection_exists()
        
        points = []
        for chunk in req.chunks:
            point_id = str(uuid.uuid4())
            points.append(
                PointStruct(
                    id=point_id,
                    vector=chunk.embedding,
                    payload={
                        "session_id": req.session_id,
                        "document_name": chunk.metadata.get("source", "unknown"),
                        "page": chunk.metadata.get("page", 1),
                        "chunk_index": chunk.metadata.get("chunk_index", 0),
                        "text": chunk.page_content
                    }
                )
            )
            
        logger.info("Upserting %d points for session %s into collection '%s'...", len(points), req.session_id, COLLECTION_NAME)
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )
        
        # Get count
        info = client.get_collection(COLLECTION_NAME)
        return {
            "message": "Successfully indexed chunks",
            "total_indexed_chunks": info.points_count
        }
    except Exception as e:
        logger.exception("Failed to insert vectors to Qdrant")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
def query_vectors(req: QueryRequest):
    """Perform similarity search on Qdrant, filtering points by session_id."""
    try:
        ensure_collection_exists()
        
        # Apply filter to only match vectors from this specific user's session
        filter_condition = Filter(
            must=[
                FieldCondition(
                    key="session_id",
                    match=MatchValue(value=req.session_id)
                )
            ]
        )
        
        threshold = req.similarity_threshold if req.similarity_threshold is not None else DEFAULT_RELEVANCE_THRESHOLD
        
        search_result = client.query_points(
            collection_name=COLLECTION_NAME,
            query=req.query_embedding,
            query_filter=filter_condition,
            limit=req.top_k,
            score_threshold=threshold
        )
        
        results = []
        for item in search_result.points:
            results.append({
                "index": item.id,
                "similarity": item.score,
                "metadata": item.payload
            })
            
        logger.info("Found %d relevant results in Qdrant for session %s (threshold=%.2f)", len(results), req.session_id, threshold)
        return {"results": results}
    except Exception as e:
        logger.exception("Failed to search vectors in Qdrant")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    """Delete only the vectors associated with the specified session_id."""
    try:
        ensure_collection_exists()
        
        # Delete only points matching the session_id filter
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="session_id",
                        match=MatchValue(value=session_id)
                    )
                ]
            )
        )
        logger.info("Deleted all points in collection '%s' for session '%s'", COLLECTION_NAME, session_id)
        return {"message": f"Successfully deleted vectors for session {session_id}"}
    except Exception as e:
        logger.exception("Failed to delete vectors for session_id %s", session_id)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
def get_stats():
    """Get shared collection stats."""
    try:
        if client.collection_exists(COLLECTION_NAME):
            info = client.get_collection(COLLECTION_NAME)
            return {
                "has_index": info.points_count > 0,
                "total_indexed_chunks": info.points_count
            }
        return {
            "has_index": False,
            "total_indexed_chunks": 0
        }
    except Exception:
        logger.warning("Could not contact Qdrant to fetch stats")
        return {
            "has_index": False,
            "total_indexed_chunks": 0
        }

@app.get("/health")
def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8001, reload=True)
