import logging
import re
import unicodedata
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG Preprocessing & Embedding Service")

# ── NLTK Setup ────────────────────────────────────────────────────────
_nltk_ready = False

def _ensure_nltk():
    """Download NLTK data once, lazily on first use."""
    global _nltk_ready
    if _nltk_ready:
        return
    import nltk
    for resource in ["punkt", "punkt_tab", "wordnet", "stopwords"]:
        try:
            if resource.startswith("punkt"):
                nltk.data.find(f"tokenizers/{resource}")
            else:
                nltk.data.find(f"corpora/{resource}")
        except LookupError:
            logger.info("Downloading NLTK resource: %s", resource)
            try:
                nltk.download(resource, quiet=True)
            except Exception as e:
                logger.error("Failed to download NLTK resource %s: %s", resource, e)
    _nltk_ready = True

# ── Text Cleaning & Lemmatization Functions ───────────────────────────
def clean_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    text = re.sub(r"\n\s*[-–—]?\s*\d+\s*[-–—]?\s*\n", "\n", text)
    text = re.sub(r"\n\s*Page\s+\d+\s*(of\s+\d+)?\s*\n", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"[=\-_]{5,}", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return text.strip()

def normalize_text(text: str) -> str:
    if not text:
        return ""
    replacements = {
        "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text

def lemmatize_text(text: str) -> str:
    if not text:
        return ""
    _ensure_nltk()
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    lemmatizer = WordNetLemmatizer()
    processed_lines = []
    for line in text.split("\n"):
        if not line.strip():
            processed_lines.append("")
            continue
        try:
            tokens = word_tokenize(line)
            lemmatized = [lemmatizer.lemmatize(token) for token in tokens]
            processed_lines.append(" ".join(lemmatized))
        except Exception:
            processed_lines.append(line)
    return "\n".join(processed_lines)

def preprocess_text(text: str) -> str:
    text = clean_text(text)
    text = normalize_text(text)
    text = lemmatize_text(text)
    return text

# ── Model Lazy Loading ───────────────────────────────────────────────
_model = None

def get_model():
    global _model
    if _model is None:
        model_name = "all-MiniLM-L6-v2"
        logger.info("Loading embedding model: %s...", model_name)
        _model = SentenceTransformer(model_name)
        logger.info("Embedding model loaded successfully.")
    return _model

# ── Pydantic Request Models ──────────────────────────────────────────
class DocDict(BaseModel):
    page_content: str
    metadata: Dict[str, Any]

class PreprocessRequest(BaseModel):
    documents: List[DocDict]
    chunk_size: int = 1000
    chunk_overlap: int = 200

class QueryRequest(BaseModel):
    query: str

# ── Endpoints ────────────────────────────────────────────────────────
@app.post("/preprocess-embed")
def preprocess_and_embed(req: PreprocessRequest):
    """Clean, normalize, lemmatize, chunk, and embed documents."""
    try:
        from langchain_core.documents import Document
        
        # 1. Preprocess documents
        preprocessed_docs = []
        for doc in req.documents:
            clean = preprocess_text(doc.page_content)
            preprocessed_docs.append(
                Document(page_content=clean, metadata=doc.metadata)
            )
            
        # 2. Chunk documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_documents(preprocessed_docs)
        logger.info("Split into %d chunks", len(chunks))
        
        if not chunks:
            return {"chunks": []}
            
        # 3. Generate embeddings
        model = get_model()
        texts = [chunk.page_content for chunk in chunks]
        embeddings = model.encode(texts)
        
        # 4. Compile response
        response_chunks = []
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            chunk.metadata["chunk_index"] = i
            response_chunks.append({
                "page_content": chunk.page_content,
                "metadata": chunk.metadata,
                "embedding": emb.tolist()
            })
            
        return {"chunks": response_chunks}
        
    except Exception as e:
        logger.exception("Failed in preprocess-embed")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/embed-query")
def embed_query(req: QueryRequest):
    """Generate vector embedding for a query string."""
    try:
        model = get_model()
        emb = model.encode([req.query])[0]
        return {"embedding": emb.tolist()}
    except Exception as e:
        logger.exception("Failed in embed-query")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
