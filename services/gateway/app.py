import logging
import os
import time
import uuid
import threading
from pathlib import Path
import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session
from werkzeug.utils import secure_filename
from langchain_groq import ChatGroq

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB max upload
app.secret_key = os.getenv("FLASK_SECRET_KEY", "prod-rag-secret-key-12345!")

# Support Gateway local directory for forwarding stream
PERSISTENCE_BASE = Path(os.getenv("PERSISTENCE_DIR", "."))
UPLOAD_DIR = PERSISTENCE_BASE / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".csv", ".xlsx", ".docx", ".json", ".md", ".markdown", ".html", ".htm"}

# Microservice URLs
INGEST_SERVICE_URL = os.getenv("INGEST_SERVICE_URL", "http://localhost:8002")
PREPROCESS_SERVICE_URL = os.getenv("PREPROCESS_SERVICE_URL", "http://localhost:8000")
VECTOR_SERVICE_URL = os.getenv("VECTOR_SERVICE_URL", "http://localhost:8001")

# Global session inactivity tracker (session_id -> last_activity_timestamp)
session_last_activity = {}

@app.before_request
def ensure_session():
    """Ensure every user has a session_id and update its activity timestamp."""
    # Skip session logic for static assets if possible
    if request.path.startswith("/static"):
        return
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
        session["uploaded_files"] = []
    
    # Update activity
    sid = session["session_id"]
    session_last_activity[sid] = time.time()

# Background thread to sweep inactive sessions after 30 minutes (1800 seconds)
def cleanup_expired_sessions():
    while True:
        try:
            time.sleep(60)  # check once per minute
            now = time.time()
            expired = []
            for sid, last_active in list(session_last_activity.items()):
                if now - last_active > 1800:
                    expired.append(sid)
            
            for sid in expired:
                logger.info("Session %s expired due to inactivity. Cleaning up Qdrant points...", sid)
                try:
                    res = requests.delete(f"{VECTOR_SERVICE_URL}/session/{sid}", timeout=10)
                    if res.status_code != 200:
                        logger.error("Failed to delete expired session %s vectors: %s", sid, res.text)
                except Exception as e:
                    logger.error("Error deleting expired session %s vectors: %s", sid, str(e))
                session_last_activity.pop(sid, None)
        except Exception as e:
            logger.error("Error in background session cleanup thread: %s", str(e))

cleanup_thread = threading.Thread(target=cleanup_expired_sessions, daemon=True)
cleanup_thread.start()

# Initialize LLM
_llm = None

def get_llm():
    global _llm
    if _llm is None:
        groq_api_key = os.getenv("GROQ_API_KEY", "")
        if not groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. "
                "Provide GROQ_API_KEY in environment variables."
            )
        llm_model = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
        _llm = ChatGroq(groq_api_key=groq_api_key, model_name=llm_model)
        logger.info("Groq LLM initialized: %s", llm_model)
    return _llm

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/upload", methods=["POST"])
def upload_files():
    """Upload documents, extract, embed, and index through the microservices."""
    if "files" not in request.files:
        return jsonify({"error": "No files provided"}), 400

    files = request.files.getlist("files")
    uploaded, errors = [], []

    session_id = session.get("session_id")
    if not session_id:
        return jsonify({"error": "No active session"}), 400

    if "uploaded_files" not in session:
        session["uploaded_files"] = []

    # Store files in a temporary path on the gateway to stream
    temp_filepaths = []
    for file in files:
        if not file.filename:
            continue
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            errors.append(f"Unsupported: {file.filename} ({ext})")
            continue
        filename = secure_filename(file.filename)
        file_path = UPLOAD_DIR / f"{session_id}_{filename}"
        file.save(str(file_path))
        temp_filepaths.append((filename, file_path, ext.lstrip(".")))

    if not temp_filepaths:
        return jsonify({"error": "No valid files uploaded", "details": errors}), 400

    try:
        # Step 1: Forward each file to Ingestion Service to extract content
        all_extracted_docs = []
        for filename, filepath, file_type in temp_filepaths:
            with open(filepath, "rb") as f:
                logger.info("Forwarding %s to Ingestion service...", filename)
                res = requests.post(f"{INGEST_SERVICE_URL}/upload", files={"file": (filename, f)})
                if res.status_code != 200:
                    raise Exception(f"Ingestion service error for {filename}: {res.text}")
                data = res.json()
                
                # Tag documents with session metadata
                for doc in data["documents"]:
                    doc["metadata"] = {
                        "source": filename,
                        "session_id": session_id
                    }
                all_extracted_docs.extend(data["documents"])

        if not all_extracted_docs:
            raise Exception("Could not extract content from uploaded files")

        # Step 2: Send extracted text to Preprocessing & Embedding Service
        logger.info("Forwarding %d documents to Preprocess & Embedding service...", len(all_extracted_docs))
        embed_res = requests.post(
            f"{PREPROCESS_SERVICE_URL}/preprocess-embed",
            json={
                "documents": all_extracted_docs,
                "chunk_size": int(os.getenv("CHUNK_SIZE", 1000)),
                "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", 200))
            }
        )
        if embed_res.status_code != 200:
            raise Exception(f"Preprocess/Embedding service error: {embed_res.text}")
        
        embed_data = embed_res.json()
        chunks = embed_data.get("chunks", [])

        # Step 3: Send chunks + embeddings to Vector Database Service
        logger.info("Forwarding %d chunks to Qdrant Vector Store service for session %s...", len(chunks), session_id)
        vector_res = requests.post(
            f"{VECTOR_SERVICE_URL}/vectors",
            json={
                "session_id": session_id,
                "chunks": chunks
            }
        )
        if vector_res.status_code != 200:
            raise Exception(f"Vector Database service error: {vector_res.text}")
        
        vector_data = vector_res.json()
        total_chunks = vector_data.get("total_indexed_chunks", 0)

        # Update files listed in session cookie
        existing_files = {f["name"] for f in session["uploaded_files"]}
        for filename, filepath, file_type in temp_filepaths:
            if filename not in existing_files:
                session["uploaded_files"].append({
                    "name": filename,
                    "size": filepath.stat().st_size,
                    "type": file_type
                })
        session.modified = True

        return jsonify({
            "message": f"Successfully uploaded, preprocessed, and indexed {len(temp_filepaths)} file(s)",
            "files": [f[0] for f in temp_filepaths],
            "total_chunks": total_chunks,
            "errors": errors,
        })

    except Exception as e:
        logger.exception("Ingestion/Indexing pipeline failed")
        return jsonify({"error": f"Indexing pipeline failed: {str(e)}"}), 500
    finally:
        # IMMEDIATELY delete uploaded files from the gateway node
        for _, filepath, _ in temp_filepaths:
            if filepath.exists():
                try:
                    filepath.unlink()
                except Exception as ex:
                    logger.error("Failed to delete local temp file %s: %s", filepath, ex)

@app.route("/api/query", methods=["POST"])
def query_documents():
    """Query indexed documents using the microservices mesh."""
    data = request.get_json()
    if not data or not data.get("query"):
        return jsonify({"error": "No query provided"}), 400

    query = data["query"].strip()
    top_k = data.get("top_k", 5)

    session_id = session.get("session_id")
    if not session_id:
        return jsonify({"error": "No active session"}), 400

    try:
        # Step 1: Embed the query string
        logger.info("Requesting query embedding for session %s: %s", session_id, query)
        embed_res = requests.post(
            f"{PREPROCESS_SERVICE_URL}/embed-query",
            json={"query": query}
        )
        if embed_res.status_code != 200:
            raise Exception(f"Embedding service query error: {embed_res.text}")
        
        query_embedding = embed_res.json()["embedding"]

        # Step 2: Query the Vector Database Service
        logger.info("Querying Qdrant Vector Database for session %s...", session_id)
        vector_res = requests.post(
            f"{VECTOR_SERVICE_URL}/query",
            json={
                "session_id": session_id,
                "query_embedding": query_embedding,
                "top_k": top_k
            }
        )
        if vector_res.status_code != 200:
            raise Exception(f"Vector database query error: {vector_res.text}")
        
        results = vector_res.json().get("results", [])

        # Step 3: Build context prompt and call Groq LLM
        chunk_details = []
        seen_sources = {}
        for r in results:
            meta = r.get("metadata")
            if not meta:
                continue
            text = meta.get("text", "").strip()
            source = meta.get("document_name", "unknown")
            similarity = r.get("similarity", 0)
            if not text:
                continue

            source_name = os.path.basename(source)
            chunk_details.append({
                "text": text,
                "source": source_name,
                "similarity": round(similarity * 100, 1),
            })
            if source_name not in seen_sources or similarity > seen_sources[source_name]:
                seen_sources[source_name] = similarity

        sources = [
            {"name": name, "relevance": round(sim * 100, 1)}
            for name, sim in sorted(seen_sources.items(), key=lambda x: x[1], reverse=True)
        ]

        if chunk_details:
            context_parts = [
                f"[Source: {c['source']} | Relevance: {c['similarity']}%]\n{c['text']}"
                for c in chunk_details
            ]
            context = "\n\n---\n\n".join(context_parts)
            has_relevant_context = True
        else:
            context = "NO RELEVANT CONTEXT FOUND IN UPLOADED DOCUMENTS."
            has_relevant_context = False

        prompt = (
            "You are a precise document analysis and question-answering assistant. "
            "You have access to retrieved context from the user's uploaded documents. "
            "Your objective is to answer the query as accurately as possible by combining retrieved context and your general knowledge according to these strict rules:\n\n"
            "1. **Primary Source**: If relevant information is found in the retrieved context, use it as your primary source to answer. Maintain high fidelity to the source documents.\n"
            "2. **Partial Answer**: If the retrieved context only partially answers the query, answer using the context first, then supplement the rest of the answer using your general knowledge. Clearly separate and prioritize the retrieved information.\n"
            "3. **General Knowledge Fallback**: If no relevant context is found, or if the context says 'NO RELEVANT CONTEXT FOUND IN UPLOADED DOCUMENTS.', do NOT refuse to answer, do NOT say 'No relevant content found', and do NOT say you cannot answer. Instead, answer the question fully and accurately using your own general knowledge.\n"
            "4. **No Attribution Fabrication**: Never invent or attribute any facts, figures, or claims to the uploaded documents unless they are explicitly present in the provided context.\n"
            "5. **Source Citation**: When you use information from the retrieved context, mention the document source name(s) in your response.\n"
            "6. **Formatting**: Output your response in clear, well-structured Markdown (using bolding, lists, and headers where appropriate).\n\n"
            f"Retrieved Context:\n{context}\n\n"
            f"Query: {query}\n\n"
            "Answer:"
        )

        llm = get_llm()
        response = llm.invoke(prompt)

        return jsonify({
            "query": query,
            "summary": response.content,
            "sources": sources,
            "relevant_chunks": [
                {
                    "text": c["text"][:200] + ("..." if len(c["text"]) > 200 else ""),
                    "source": c["source"],
                    "similarity": c["similarity"],
                }
                for c in chunk_details
            ],
            "is_relevant": has_relevant_context,
        })

    except Exception as e:
        logger.exception("Query orchestrator failed")
        return jsonify({"error": f"Query failed: {str(e)}"}), 500

@app.route("/api/documents", methods=["GET"])
def list_documents():
    """List uploaded files for this session and query stats."""
    files = session.get("uploaded_files", [])
    total_chunks = 0
    try:
        res = requests.get(f"{VECTOR_SERVICE_URL}/stats")
        if res.status_code == 200:
            total_chunks = res.json().get("total_indexed_chunks", 0)
    except Exception:
        logger.warning("Could not contact vector database service to fetch stats")

    return jsonify({
        "files": files,
        "total_indexed_chunks": total_chunks,
    })

@app.route("/api/session", methods=["DELETE"])
def clear_session():
    """Clear session data and delete vectors from Qdrant."""
    session_id = session.get("session_id")
    if session_id:
        try:
            res = requests.delete(f"{VECTOR_SERVICE_URL}/session/{session_id}")
            if res.status_code != 200:
                logger.error("Failed to notify Vector Service of session deletion: %s", res.text)
        except Exception as e:
            logger.error("Failed to clear vectors: %s", str(e))
        
        session_last_activity.pop(session_id, None)

    session.clear()
    return jsonify({"message": "Session and all associated vectors cleared successfully."})

@app.route("/health", methods=["GET"])
def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
