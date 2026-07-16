import logging
import os
import shutil
from pathlib import Path
from typing import List, Dict, Any
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG Ingestion Service")

TEMP_DIR = Path("/tmp/ingestion_uploads")
TEMP_DIR.mkdir(parents=True, exist_ok=True)

from html.parser import HTMLParser

class MLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reset()
        self.strict = False
        self.convert_charrefs = True
        self.text = []
    def handle_data(self, d):
        self.text.append(d)
    def get_data(self):
        return "".join(self.text)

def strip_html_tags(html_content: str) -> str:
    stripper = MLStripper()
    stripper.feed(html_content)
    return stripper.get_data()

def parse_document(file_path: Path) -> List[Dict[str, Any]]:
    """Parse a single file using LangChain loaders and return serializable dicts."""
    ext = file_path.suffix.lower()
    try:
        if ext == ".pdf":
            loader = PyPDFLoader(str(file_path))
            loaded = loader.load()
        elif ext in (".txt", ".md", ".markdown"):
            loader = TextLoader(str(file_path))
            loaded = loader.load()
        elif ext in (".html", ".htm"):
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                raw_html = f.read()
            clean_txt = strip_html_tags(raw_html)
            return [{"page_content": clean_txt, "metadata": {"source": file_path.name}}]
        elif ext == ".csv":
            loader = CSVLoader(str(file_path))
            loaded = loader.load()
        elif ext == ".xlsx":
            try:
                from langchain_community.document_loaders.excel import UnstructuredExcelLoader
                loader = UnstructuredExcelLoader(str(file_path))
                loaded = loader.load()
            except ImportError:
                logger.warning("Excel support unavailable. Install openpyxl.")
                return []
        elif ext == ".docx":
            try:
                from langchain_community.document_loaders import Docx2txtLoader
                loader = Docx2txtLoader(str(file_path))
                loaded = loader.load()
            except ImportError:
                logger.warning("Word support unavailable. Install docx2txt.")
                return []
        elif ext == ".json":
            # For JSON, read file contents and create a single document
            import json
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            return [{"page_content": content, "metadata": {"source": file_path.name}}]
        else:
            logger.warning("Unsupported file type: %s", file_path.name)
            return []

        # Convert LangChain Document objects to dicts
        documents = []
        for doc in loaded:
            documents.append({
                "page_content": doc.page_content,
                "metadata": {
                    "source": file_path.name,
                    **doc.metadata
                }
            })
        logger.info("Loaded %d documents from %s", len(documents), file_path.name)
        return documents

    except Exception as e:
        logger.exception("Failed to parse file %s: %s", file_path.name, str(e))
        return []

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Uploads a file, saves it temporarily, extracts the text content, and returns it."""
    file_path = TEMP_DIR / file.filename
    try:
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Parse document
        docs = parse_document(file_path)
        if not docs:
            raise HTTPException(status_code=400, detail=f"Unsupported format or empty content in {file.filename}")

        return {"filename": file.filename, "documents": docs}
    finally:
        # Clean up temp file
        if file_path.exists():
            file_path.unlink()

@app.get("/health")
def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8002, reload=True)
