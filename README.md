# Session-Isolated RAG Pipeline: Decoupled Microservices Architecture

A production-grade, highly scalable, and containerized Retrieval-Augmented Generation (RAG) pipeline. This system decomposes the traditional monolithic RAG architecture into independent, stateless Dockerized microservices coordinated by a central API Gateway and backed by a cluster-ready Qdrant vector database. It implements strict multi-user session-level data isolation, automatic 30-minute inactivity context recycling, and zero-persistence landing zones for temporary documents.

---

## Badges

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100.0-green.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Flask](https://img.shields.io/badge/Flask-3.0.0-lightgrey.svg?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/Docker-24.0-blue.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-1.8.0-red.svg?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1.0-orange.svg?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Groq](https://img.shields.io/badge/Groq-Llama%203.1-orange.svg)](https://groq.com/)
[![Azure](https://img.shields.io/badge/Azure-Container%20Apps-blue.svg?logo=microsoftazure&logoColor=white)](https://azure.microsoft.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## License

This project is licensed under the **MIT License**. You are free to copy, modify, distribute, and run this code in both commercial and open-source applications, provided that credit is attributed to the original authors.

---

## 1. Project Motivation

### Why Retrieval-Augmented Generation (RAG) Exists
Large Language Models (LLMs) are trained on vast, static corpora of text. While they exhibit impressive general reasoning capabilities, they suffer from two major limitations in enterprise environments:
1. **Knowledge Cutoffs**: They lack information about events or data created after their training checkpoint.
2. **Private Data Blindness**: They cannot access proprietary documents, student records, intellectual property, or internal corporate data unless fine-tuned (which is slow, expensive, and dilutes general reasoning capabilities).

RAG solves these problems by decoupling the LLM's **parametric memory** (general reasoning learned during training) from its **non-parametric memory** (retrieved real-time documents). When a user asks a question, the system searches an external knowledge repository for relevant facts, compiles them into a context window, and prompts the LLM to generate an answer backed strictly by this retrieved evidence.

```
       Parametric Memory (LLM)  <─── Decoupled ───>  Non-Parametric Memory (Vector DB)
      [General Reasoning & Grammar]                 [Dynamic, Private, real-time Knowledge]
```

### Why LLM Hallucinations Occur
Hallucinations occur when an LLM generates text that is semantically coherent but factually incorrect or unsupported by its source data. This stems from the model's fundamental nature as a **probabilistic next-token predictor**. An LLM does not perform active lookup of truth; it calculates the highest mathematical probability of the next word based on patterns in its weights. If it lacks exact data, it will interpolate a plausible-sounding but completely fabricated answer (hallucination).

### How RAG Reduces Hallucinations
RAG provides the LLM with a "closed-book search" turned "open-book exam". By injecting a verified, highly relevant context passage directly into the prompt template and instructing the model to rely *only* on that context, the temperature and probability space of generation are constrained. The model no longer has to guess facts; it reads them directly from the prompt payload and formats them.

### Why Vector Search is Necessary
Keyword-based lexical search (e.g., TF-IDF, BM25) looks for exact string matches. However, it fails when:
*   A query uses synonyms (e.g., searching for "automobile" when the document says "car").
*   A query is phrased as a complex question instead of key fragments.
*   The search requires understanding the grammatical context and core meaning of a sentence.

Vector search translates words, sentences, or paragraphs into high-dimensional vectors (lists of floating-point numbers) using neural network embedding models. These models map text to coordinates in a vector space where **semantic similarity translates to spatial proximity**. By computing the distance between a query vector and document vectors, the system retrieves content that is semantically similar, even if they share zero matching words.

### Business Use Cases & Solved Problems
1.  **Isolated Customer Service Hubs**: Supporting multiple enterprise clients on a single multi-tenant server without cross-talk or data leaks.
2.  **Stateless Document Auditing**: Allowing financial analysts, lawyers, or researchers to upload confidential PDFs, ask immediate questions, and exit without leaving any trace of private data on the hosting infrastructure.
3.  **Dynamic Academic Portals**: Providing students with personalized study sessions for specific lecture notes where contexts disappear once they close the browser tab.

---

## 2. Complete Feature List

*   **Multi-Format Document Parsing**: Fully decoupled ingestion supporting PDF (`PyPDFLoader`), DOCX (`Docx2txtLoader`), CSV (`CSVLoader`), Text (`TextLoader`), Markdown (`TextLoader`), and HTML (using a custom zero-dependency `html.parser` MLStripper).
*   **Decoupled Text Normalization**: Advanced cleaning pipeline performing Unicode normalization (NFKD), carriage return stripping, structural page number scrubbing, and lemmatization via NLTK (WordNetLemmatizer).
*   **Recursive Character Chunking**: Smart text segmentation using hierarchical separators (`\n\n`, `\n`, ` `, `""`) with configurable chunk sizes and overlaps to prevent context boundary fracturing.
*   **384-Dimensional Neural Embeddings**: Localized CPU execution of Hugging Face's `all-MiniLM-L6-v2` transformer model for high-efficiency semantic vector generation.
*   **Strict Multi-User Session Isolation**: Secure, client-side cookie-stored UUID session IDs. All vector storage, retrieval, and deletion queries require a matching session ID constraint, creating virtual sandboxes within a single shared database collection.
*   **Stateless File Lifecycles**: Original uploaded files are deleted from Gateway disk storage and Ingestion container directories *immediately* after text extraction is complete. File lists are tracked purely inside signed, client-side session cookies.
*   **Automatic 30-Minute Inactivity Context Recycling**: Background daemon thread monitors active session activity timestamps, automatically deleting vector registries in Qdrant for sessions inactive for over 30 minutes.
*   **Containerized Production Compose Mesh**: Complete Docker network orchestration using dedicated healthchecks, container DNS routing, and persistent storage bounds tied strictly to the Qdrant DB.
*   **Azure Container Apps (ACA) Ready**: Native support for environment variables, decoupled ports, and port forwarding suited for Azure Container Registry (ACR) builds.

---

## 3. System Architecture & Diagram

The system employs a decentralized microservice architecture. All API nodes are lightweight, containerized Python instances running independently.

### System Architecture Diagram

```mermaid
flowchart TB
    User([Web Client]) <-->|HTTP: Port 5000 / Session Cookie| Gateway[rag-gateway]
    
    subgraph "Microservice Mesh"
        Gateway <-->|HTTP POST: Port 8002 /upload| Ingestion[rag-ingestion]
        Gateway <-->|HTTP POST: Port 8000 /preprocess-embed| Prep[rag-preembed]
        Gateway <-->|HTTP POST: Port 8001 /vectors & /query| VectorAPI[rag-vectorapi]
    end

    VectorAPI <-->|TCP: Port 6333| Qdrant[(Qdrant DB)]
    Gateway -->|HTTPS / API Key| Groq[Groq Llama-3.1 API]
    
    subgraph "Storage Bounds"
        Qdrant <-->|Mount| Vol[(qdrant_storage)]
    end
```

### Deployment Network Architecture

```mermaid
flowchart LR
    Browser([User Browser]) -->|Public Ingress| GatewayContainer[rag-gateway Container]
    
    subgraph "Private Virtual Bridge (rag-network)"
        GatewayContainer -->|Internal DNS| IngestionContainer[rag-ingestion Container:8002]
        GatewayContainer -->|Internal DNS| PrepContainer[rag-preembed Container:8000]
        GatewayContainer -->|Internal DNS| VectorContainer[rag-vectorapi Container:8001]
        VectorContainer -->|Internal DNS| QdrantContainer[qdrant Container:6333]
    end
```

### Detailed Network & Communication Specifications
*   **Browser ➔ `rag-gateway`**: Communicates over public Ingress (Port `5000` mapped from host). The browser sends multipart form files or JSON query structures, passing the signed Flask session cookie.
*   **`rag-gateway` ➔ `rag-ingestion`**: Internal REST call over the bridge network (`http://rag-ingestion:8002/upload`). Streams the binary files as multipart payloads.
*   **`rag-gateway` ➔ `rag-preembed`**: Internal REST call (`http://rag-preembed:8000/preprocess-embed`). Sends a JSON payload containing raw document text, source name, and `session_id`.
*   **`rag-gateway` ➔ `rag-vectorapi`**: Internal REST call (`http://rag-vectorapi:8001/vectors` or `/query`). Sends pre-calculated embedding coordinates, metadata, and the validating `session_id`.
*   **`rag-vectorapi` ➔ `qdrant`**: Direct TCP connection (`http://qdrant:6333`) using the Qdrant gRPC or REST client. Pushes raw points or issues queries with boolean payload filter structures.
*   **`rag-gateway` ➔ Groq**: Outbound HTTPS request to Groq Cloud endpoints. Transmits the system instruction template, the user query, and the compiled context string under a secure authorization bearer token.

---

## 4. Microservices Deep Dive

### A. Gateway Service (`services/gateway`)
The Gateway serves as the centralized orchestrator and UI provider. Built with Flask and Gunicorn, it handles user session state and coordinates downstream processing.
*   **Flask Session Management**: Uses Flask's signed cookie sessions. Upon visiting the page, if `session_id` is missing, the Gateway generates a UUID and initializes `uploaded_files` as an empty array.
*   **Inactivity Daemon**: A background Python daemon thread runs a loop once a minute. It compares the current time with the timestamps stored in `session_last_activity` (populated on every request). If `current_time - last_activity > 1800` (30 minutes), the daemon calls the Vector API to delete the session's vectors, then drops the session ID from tracking.
*   **Zero-Persistence uploads**: Files uploaded by the browser are saved locally under a unique filename (`{session_id}_{filename}`). They are forwarded to the Ingestion service and deleted immediately inside a `finally` block, ensuring no documents persist on the gateway container.
*   **Directory Structure**:
    ```
    services/gateway/
    ├── app.py              # Main Flask router & Daemon thread
    ├── requirements.txt    # Flask, Gunicorn, ChatGroq, requests
    ├── Dockerfile          # Builds python:3.11-slim image with Healthcheck
    ├── .env.example        # Reference environment keys
    ├── static/
    │   └── style.css       # Premium CSS stylesheet
    └── templates/
        └── index.html      # UI dashboard template
    ```
*   **Request Lifecycle (Upload)**:
    1. Receives file stream ➔ Saves to `/app/uploads/{session_id}_{filename}`.
    2. Calls Ingestion ➔ Extracts raw text passages.
    3. Calls Prep-Embed ➔ Receives 384-dimensional vector chunks.
    4. Calls Vector API ➔ Indexes vectors.
    5. Deletes local file ➔ Updates session cookie with file info.

---

### B. Ingestion Service (`services/ingestion`)
The Ingestion service is a stateless, specialized parser built on FastAPI and Uvicorn. It receives raw document binaries and extracts clean string content.
*   **Document Isolation**: File parsing is isolated to its own container to isolate CPU and memory usage during file processing, preventing parsing loads from blocking UI operations.
*   **Supported Parsers**:
    *   **PDF**: Parsed via `PyPDFLoader`, extracting content page-by-page.
    *   **DOCX**: Parsed using `Docx2txtLoader` to process Microsoft Word files.
    *   **CSV**: Parsed using `CSVLoader`, converting row values into records.
    *   **TXT & Markdown**: Loaded as plain text via `TextLoader`.
    *   **HTML**: Stripped using Python's standard `html.parser` to extract readable text without external library dependencies.
*   **Immediate Cleanup**: Implements a `finally` block in its `/upload` route, ensuring uploaded files are unlinked from the `/tmp` directory immediately after extraction is completed.
*   **Folder Structure**:
    ```
    services/ingestion/
    ├── app.py              # FastAPI endpoints
    ├── requirements.txt    # FastAPI, Uvicorn, LangChain loaders, PyPDF
    └── Dockerfile          # slim image with urllib health checks
    ```

---

### C. Preprocessing & Embedding Service (`services/prep-embed`)
This service performs text normalization, NLTK-based lemmatization, document segmentation, and neural vector encoding.
*   **NLTK Lemmatization**: Tokenizes sentences using NLTK `punkt` and lemmatizes words to their base forms using the `WordNetLemmatizer` (e.g., "running" or "runs" normalize to "run"), improving similarity matching.
*   **Recursive Character Splitting**: Splitting documents recursively ensures paragraphs remain intact. By breaking down text hierarchically using a sequence of separators (`\n\n`, `\n`, ` `, `""`), it fits text into the target `chunk_size` while retaining logical context.
*   **Neural Embeddings**: Uses `sentence-transformers/all-MiniLM-L6-v2` to convert text chunks into 384-dimensional floating-point vectors.
*   **Folder Structure**:
    ```
    services/prep-embed/
    ├── app.py              # Chunking & embedding logic
    ├── requirements.txt    # torch-cpu, sentence-transformers, nltk
    └── Dockerfile          # Downloads NLTK and SentenceTransformer models at build time
    ```

---

### D. Vector API Service (`services/vectorstore`)
The Vector API service acts as a secure proxy to the external Qdrant instance.
*   **Qdrant Client Proxy**: Rather than letting the Gateway talk directly to Qdrant, this service acts as a security barrier, structuring points, injecting payload constraints, and exposing endpoints for session-specific operations.
*   **Payload Structuring**: When receiving chunks, it structures each point with a UUID and a payload containing `session_id`, `document_name`, `page`, `chunk_index`, and `text`.
*   **Collection Management**: Ensures the shared collection `rag_documents` exists on startup with 384 dimensions and Cosine distance configuration.
*   **Folder Structure**:
    ```
    services/vectorstore/
    ├── app.py              # FastAPI routes interacting with Qdrant
    ├── requirements.txt    # fastapi, uvicorn, qdrant-client
    └── Dockerfile          # slim image with health check
    ```

---

## 5. Qdrant Vector Database

### Collections, Points, and Payloads
*   **Collections**: Equivalent to tables in a relational database. We utilize a single collection named `rag_documents`. This shared collection approach is highly performant compared to creating one collection per user, which incurs significant overhead.
*   **Points**: The fundamental records of Qdrant. Each point contains:
    1.  `id`: A unique UUID.
    2.  `vector`: A list of 384 floats representing the semantic coordinates.
    3.  `payload`: A JSON map containing metadata and text content.
*   **Payloads**: Key-value metadata attached to points. In this system, every point contains:
    ```json
    {
      "session_id": "c7117b3c-8433-4dfa-b1db-9b4e6d42531a",
      "document_name": "lecture_notes.pdf",
      "page": 4,
      "chunk_index": 12,
      "text": "supervised learning involves training a model on labeled data..."
    }
    ```

### Distance Metrics & Cosine Distance
Qdrant is configured to calculate vector similarity using **Cosine Distance**. This metric evaluates the cosine of the angle between two vectors, focusing on direction rather than magnitude. This is particularly useful for text search since it evaluates the relative occurrence of semantic patterns, regardless of document length.

$$\text{Cosine Similarity} = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$

### Why Qdrant Instead of FAISS?

| Feature / Limit | FAISS (Facebook AI Similarity Search) | Qdrant Database (Industry Standard) |
| :--- | :--- | :--- |
| **Storage Architecture** | In-memory library. Requires saving to a local binary file. | Persistent, production-ready server running as an independent process. |
| **Metadata Support** | No native metadata payload support. Requires keeping a secondary pickle file (`.pkl`). | Native payload support. Text and vectors are stored together in a single point. |
| **Concurrency** | Single-process. Reading and writing concurrently causes index corruption. | Multi-client concurrency with transactional locking and distributed consensus. |
| **Filtering** | Cannot easily filter. Must retrieve all matches first, then apply post-filtering. | Pre-filtering using payload indexes (filters before calculating distances). |
| **Deployability** | Hard to scale. Requires mounting shared filesystems or rebuilding indexes. | Horizontal scaling, replication, clustering, and cloud-native hosting out of the box. |

---

## 6. Complete Request Lifecycle

### Detailed Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User as User Browser
    participant GW as Gateway Service
    participant IN as Ingestion Service
    participant PE as Prep-Embed Service
    participant VS as Vector API Service
    participant QD as Qdrant DB
    participant LLM as Groq Cloud API

    Note over User, GW: Step 1: Upload Documents
    User->>GW: POST /api/upload (Files)
    GW->>GW: Save temp files on disk
    GW->>IN: POST /upload (Stream File)
    IN->>IN: Extract raw text & delete temp upload
    IN-->>GW: Return JSON (Raw text + metadata)
    GW->>PE: POST /preprocess-embed (JSON raw text)
    PE->>PE: Clean, lemmatize, chunk & embed
    PE-->>GW: Return JSON (Chunks + Embeddings)
    GW->>VS: POST /vectors (Embeddings + session_id)
    VS->>QD: Upsert Points (Vector + Payload)
    QD-->>VS: Acknowledge insert
    VS-->>GW: Return count
    GW->>GW: Delete local temp files

    Note over User, GW: Step 2: Query Context
    User->>GW: POST /api/query (Question)
    GW->>PE: POST /embed-query (Question)
    PE->>PE: Embed question to 384-dim vector
    PE-->>GW: Return query vector
    GW->>VS: POST /query (Query vector + session_id)
    VS->>QD: Search vectors (Filtered by session_id)
    QD-->>VS: Return Top-K matched points
    VS-->>GW: Return filtered results
    GW->>GW: Compile prompt (Context + Question)
    GW->>LLM: POST /chat/completions (Prompt payload)
    LLM-->>GW: Return generated answer (Markdown)
    GW-->>User: Render Markdown response

    Note over User, GW: Step 3: Lifecycle Expiry
    User->>GW: DELETE /api/session (Clear)
    GW->>VS: DELETE /session/{session_id}
    VS->>QD: Delete points matching session_id
    QD-->>VS: Acknowledge deletion
    VS-->>GW: Return success
    GW->>GW: Clear Flask session
    GW-->>User: Refresh dashboard
```

---

## 7. Text Preprocessing Details

Before chunking, text is cleaned to remove formatting artifacts from the ingestion phase:

1.  **Unicode Normalization**: Cleans characters using the Compatibility Decomposition format (`NFKD`). This converts styled variants or special ligatures into standard ASCII characters.
2.  **Whitespace Normalization**: Collapses carriage returns (`\r`), consecutive newlines (`\n{3,}` ➔ `\n\n`), and spaces (`[^\S\n]+` ➔ `" "`), formatting the text into clean blocks.
3.  **Header and Footer Removal**: Removes structural page headers and footers using regular expressions:
    *   Page number indicators: `\n\s*[-–—]?\s*\d+\s*[-–—]?\s*\n`
    *   Dynamic document page headers: `\n\s*Page\s+\d+\s*(of\s+\d+)?\s*\n`
4.  **Lemmatization**: Words are tokenized and processed by the NLTK `WordNetLemmatizer`. This maps different inflected forms of a word (e.g., "running", "ran") to its dictionary root ("run"), improving search recall.

---

## 8. Chunking Strategies & Tradeoffs

```
Original Document: "Machine learning is a field of study... Deep learning is a subset..."
                                    │
                         [Recursive Separators]
                                    │
                                ┌───┴───┐
                                ▼       ▼
                         [Chunk 1]     [Chunk 2] (with 200 character overlap)
```

We utilize the **Recursive Character Text Splitter** with a target **Chunk Size of 1000 characters** and a **Chunk Overlap of 200 characters**.

### How Recursion Works
The splitter takes a list of separators in order of priority:
1.  `\n\n` (Paragraph boundaries)
2.  `\n` (Line boundaries)
3.  ` ` (Word boundaries)
4.  `""` (Individual characters)

It checks if the text fits within the `chunk_size` limit. If not, it splits the text by the first separator (`\n\n`). If individual blocks are still too large, it splits them using the next separator (`\n`), repeating this process recursively. This keeps paragraphs together where possible, falling back to line or word splits only when necessary.

### Why Chunk Overlap Improves Retrieval
If a document is split without overlap, a key fact could be cut in half across the boundary of two chunks:
*   *Chunk A*: "... the company acquired the patent for its vaccine in"
*   *Chunk B*: "2021, showing positive clinical results..."

A semantic search query for "vaccine patent acquisition year" might struggle to match either chunk because the context is split.
By using a **200-character overlap**, both chunks retain context from the boundary:
*   *Chunk A*: "... the company acquired the patent for its vaccine in 2021..."
*   *Chunk B*: "... vaccine in 2021, showing positive clinical results..."

This ensures query vectors match successfully.

### Comparison of Chunking Methods

| Method | Description | Advantages | Disadvantages |
| :--- | :--- | :--- | :--- |
| **Fixed-Size Chunking** | Splits text at exact character counts. | Fast, simple. | Breaks sentences and words in half, losing context. |
| **Sentence Chunking** | Splits text at sentence boundaries. | Keeps sentences whole. | Chunk sizes can vary widely; lacks paragraph context. |
| **Recursive Character Splitter** | Splits hierarchically using separators. | Retains paragraph structure; consistent chunk sizes. | Requires careful tuning of size and overlap parameters. |
| **Semantic Chunking** | Analyzes distance between sentence embeddings to split at semantic shifts. | High coherence. | Computationally slow; requires running embeddings during chunking. |
| **Sliding Window** | Creates overlapping chunks by moving a window forward by a fixed stride. | Captures context across boundaries. | Computationally redundant; creates duplicate data points. |

---

## 9. Embedding Generation

This pipeline uses Hugging Face's **`all-MiniLM-L6-v2`** model to generate embeddings.

```
                  Transformer Encoder (6 Layers)
Raw Chunk ──> [Tokenization] ──> [Self-Attention Blocks] ──> [CLS Pooling] ──> 384-Dim Vector
```

### Architecture Specifications
*   **Dimensionality**: 384 dimensions. This keeps the vector footprint small while maintaining good semantic resolution.
*   **Transformer Encoder**: Uses a 6-layer MiniLM architecture with self-attention mechanisms to generate context-aware token representations.
*   **CLS Pooling**: Extracts the vector from the special classification token (`[CLS]`) at the beginning of the sequence to represent the semantic meaning of the entire chunk.

### Comparison of Embedding Models

| Embedding Model | Dimension | Model Size (MB) | Pros | Cons |
| :--- | :--- | :--- | :--- | :--- |
| **`all-MiniLM-L6-v2`** | **384** | **80 MB** | Extremely fast; low memory footprint; ideal for CPU environments. | Slightly lower accuracy on complex domain-specific text. |
| **`all-mpnet-base-v2`** | 768 | 420 MB | Higher accuracy; better semantic resolution. | Five times larger; slower execution times on CPU. |
| **`bge-large-en-v1.5`** | 1024 | 1.34 GB | State-of-the-art retrieval accuracy. | Heavy memory footprint; requires GPU acceleration in production. |
| **`text-embedding-3-small`** | 1536 | Cloud API | High accuracy; customizable dimensions. | Requires outbound internet; incurs per-token API costs. |

---

## 10. Vector Search Mechanics

```
Query: "What is supervised learning?" ➔ [Pre-Embed] ➔ Query Vector
                                                        │
                                                        ▼
                                       ┌────────────────────────────────┐
                                       │   Qdrant Similarity Search     │
                                       │                                │
                                       │  1. Pre-Filter:                │
                                       │     session_id == user_session │
                                       │                                │
                                       │  2. Compute Cosine Distance    │
                                       └────────────────────────────────┘
                                                        │
                                                        ▼
                                             Top-K Matched Passages
```

1.  **Vector Similarity Calculation**: The Vector API receives the 384-dimensional query vector and executes a similarity search against Qdrant.
2.  **Pre-Filtering**: Qdrant applies a metadata filter to isolate points matching the active `session_id` before calculating vector distances. This ensures efficient queries that never scan other users' data.
3.  **Distance Calculation**: The similarity score between the query vector $\mathbf{q}$ and candidate vectors $\mathbf{d}$ is computed using the cosine of the angle between them.
4.  **Top-K Retrieval**: Retrieves the top $K$ points (configured to $5$) with similarity scores exceeding the threshold (configured to $0.25$).
5.  **Context Construction**: The retrieved text chunks are compiled into a markdown-formatted context block, complete with document source references.

---

## 11. LLM Generation & Prompts

The Gateway service forwards the user query and retrieved context to the Groq Cloud API, utilizing the **`llama-3.1-8b-instant`** model.

### Prompt Template structure
```
You are a precise document analysis and question-answering assistant. You have access to retrieved context from the user's uploaded documents. Your objective is to answer the query as accurately as possible by combining retrieved context and your general knowledge according to these strict rules:

1. **Primary Source**: If relevant information is found in the retrieved context, use it as your primary source to answer. Maintain high fidelity to the source documents.
2. **Partial Answer**: If the retrieved context only partially answers the query, answer using the context first, then supplement the rest of the answer using your general knowledge. Clearly separate and prioritize the retrieved information.
3. **General Knowledge Fallback**: If no relevant context is found, or if the context says 'NO RELEVANT CONTEXT FOUND IN UPLOADED DOCUMENTS.', do NOT refuse to answer, do NOT say 'No relevant content found', and do NOT say you cannot answer. Instead, answer the question fully and accurately using your own general knowledge.
4. **No Attribution Fabrication**: Never invent or attribute any facts, figures, or claims to the uploaded documents unless they are explicitly present in the provided context.
5. **Source Citation**: When you use information from the retrieved context, mention the document source name(s) in your response.
6. **Formatting**: Output your response in clear, well-structured Markdown (using bolding, lists, and headers where appropriate).

Retrieved Context:
[Source: lecture_notes.pdf | Relevance: 84.2%]
supervised learning involves training a model on labeled data...

---

Query: What is supervised learning?

Answer:
```

### Parameters
*   **Model**: `llama-3.1-8b-instant`
*   **Temperature**: `0.1` (low temperature to enforce factual, deterministic answers).

---

## 12. Docker & Container Infrastructure

Each service runs inside an isolated container to ensure environment consistency.

### Dockerfile Instructions Breakdown
*   `FROM python:3.11-slim`: Uses a minimal Debian-based Python image to keep the footprint small and reduce vulnerabilities.
*   `WORKDIR /app`: Establishes `/app` as the default working directory inside the container.
*   `COPY requirements.txt .`: Copies only the dependency file first. This leverages Docker's layer caching, preventing packages from re-installing unless the requirements file changes.
*   `RUN pip install --no-cache-dir -r requirements.txt`: Installs dependencies without caching the package binaries, reducing image size.
*   `COPY app.py .`: Copies the application code.
*   `HEALTHCHECK`: Configures Docker to monitor container health by running a python command that checks the `/health` endpoint.
*   `CMD`: Specifies the command to start the service when the container boots.

---

## 13. Docker Compose Configuration

The project uses `docker-compose.yml` to define and run the multi-container application.

### Key Compose Configuration Fields
*   `container_name`: Assigns specific names to containers (`rag-gateway`, `rag-ingestion`, `rag-preembed`, `rag-vectorapi`, `qdrant`), simplifying management and CLI commands.
*   `restart: unless-stopped`: Ensures containers automatically restart if they crash, but remain stopped if manually terminated.
*   `networks`: Links all containers to the private `rag-network` bridge.
*   `volumes`: Binds the persistent volume `qdrant_storage` to `/qdrant/storage` inside the Qdrant container, preserving vectors across restarts.
*   `ports`: Maps container ports to the host machine (e.g., exposing the gateway UI on `5000:5000` and Qdrant on `6333:6333`).

---

## 14. Azure Container Apps Deployment Guide

For cloud deployments, the microservices are built and hosted using **Azure Container Registry (ACR)** and **Azure Container Apps (ACA)**.

```
Local Code ──> [Build & Push] ──> Azure Container Registry (ACR)
                                        │
                                        ▼
                         Azure Container Apps (ACA)
                     [Shared Virtual Private Network]
                                        │
            ┌───────────────────┬───────┴───────────┬───────────────────┐
            ▼                   ▼                   ▼                   ▼
    [rag-gateway]       [rag-ingestion]      [rag-preembed]      [rag-vectorapi]
   (Public Ingress)    (Private Ingress)    (Private Ingress)   (Private Ingress)
```

### Step 1: Login to Azure
```bash
az login
```

### Step 2: Create a Resource Group and Container Registry
```bash
# Create Resource Group
az group create --name RAGPipelineRG --location eastus

# Create Azure Container Registry
az acr create --resource-group RAGPipelineRG --name ragregistryportal --sku Basic
az acr login --name ragregistryportal
```

### Step 3: Build and Push Images to ACR
Build and tag the microservice images for your Azure registry:
```bash
# Gateway
docker build -t ragregistryportal.azurecr.io/rag-gateway:latest ./services/gateway
docker push ragregistryportal.azurecr.io/rag-gateway:latest

# Ingestion
docker build -t ragregistryportal.azurecr.io/rag-ingestion:latest ./services/ingestion
docker push ragregistryportal.azurecr.io/rag-ingestion:latest

# Preprocess & Embedding
docker build -t ragregistryportal.azurecr.io/rag-preembed:latest ./services/prep-embed
docker push ragregistryportal.azurecr.io/rag-preembed:latest

# Vector API
docker build -t ragregistryportal.azurecr.io/rag-vectorapi:latest ./services/vectorstore
docker push ragregistryportal.azurecr.io/rag-vectorapi:latest
```

### Step 4: Deploy Qdrant on Azure Container Apps with Persistent Storage
Azure Container Apps supports mounting **Azure Files** shares for persistent storage.

1.  **Create an Azure Storage Account and File Share**:
    ```bash
    # Create Storage Account
    az storage account create \
      --resource-group RAGPipelineRG \
      --name ragstorageacct \
      --location eastus \
      --sku Standard_LRS

    # Get Storage Key
    STORAGE_KEY=$(az storage account keys list \
      --resource-group RAGPipelineRG \
      --account-name ragstorageacct \
      --query "[0].value" \
      --output tsv)

    # Create File Share
    az storage share create \
      --name qdrantshare \
      --account-name ragstorageacct \
      --account-key $STORAGE_KEY
    ```

2.  **Create Container Apps Environment**:
    ```bash
    az containerapp env create \
      --name ragEnv \
      --resource-group RAGPipelineRG \
      --location eastus
    ```

3.  **Define Storage Mount in Container Apps Environment**:
    ```bash
    az containerapp env storage set \
      --name ragEnv \
      --resource-group RAGPipelineRG \
      --storage-name qdrantMount \
      --account-name ragstorageacct \
      --account-key $STORAGE_KEY \
      --share-name qdrantshare \
      --access-mode ReadWrite
    ```

4.  **Deploy Qdrant**:
    ```bash
    az containerapp create \
      --name qdrant \
      --resource-group RAGPipelineRG \
      --environment ragEnv \
      --image qdrant/qdrant:latest \
      --target-port 6333 \
      --ingress internal \
      --min-replicas 1 \
      --max-replicas 1 \
      --storage-mounts "qdrantMount:/qdrant/storage"
    ```

### Step 5: Deploy the Microservices
Deploy the backend microservices inside the same Container Apps environment.

1.  **Ingestion Service**:
    ```bash
    az containerapp create \
      --name rag-ingestion \
      --resource-group RAGPipelineRG \
      --environment ragEnv \
      --image ragregistryportal.azurecr.io/rag-ingestion:latest \
      --target-port 8002 \
      --ingress internal
    ```

2.  **Prep-Embed Service**:
    ```bash
    az containerapp create \
      --name rag-preembed \
      --resource-group RAGPipelineRG \
      --environment ragEnv \
      --image ragregistryportal.azurecr.io/rag-preembed:latest \
      --target-port 8000 \
      --ingress internal
    ```

3.  **Vector API Service**:
    ```bash
    az containerapp create \
      --name rag-vectorapi \
      --resource-group RAGPipelineRG \
      --environment ragEnv \
      --image ragregistryportal.azurecr.io/rag-vectorapi:latest \
      --target-port 8001 \
      --ingress internal \
      --env-vars "QDRANT_URL=http://qdrant.internal.ragEnv.eastus.azurecontainerapps.io:6333"
    ```

4.  **Gateway Service (Public Ingress)**:
    Ensure you pass your credentials as environment variables:
    ```bash
    az containerapp create \
      --name rag-gateway \
      --resource-group RAGPipelineRG \
      --environment ragEnv \
      --image ragregistryportal.azurecr.io/rag-gateway:latest \
      --target-port 5000 \
      --ingress external \
      --env-vars "GROQ_API_KEY=your_groq_api_key" \
                 "INGEST_SERVICE_URL=http://rag-ingestion.internal.ragEnv.eastus.azurecontainerapps.io:8002" \
                 "PREPROCESS_SERVICE_URL=http://rag-preembed.internal.ragEnv.eastus.azurecontainerapps.io:8000" \
                 "VECTOR_SERVICE_URL=http://rag-vectorapi.internal.ragEnv.eastus.azurecontainerapps.io:8001"
    ```

Once complete, Azure will provide a public URL for `rag-gateway` to access the RAG dashboard.

---

## 15. Project Directory Structure

```
RAG-Pipeline-using-Langchain/
├── docker-compose.yml          # Container orchestration configuration
├── README.md                   # System documentation
├── .env.example                # Root environment reference
├── services/
│   ├── gateway/                # UI and Request Orchestrator
│   │   ├── app.py              # Flask gateway logic & session daemon
│   │   ├── Dockerfile          # Builds gateway container image
│   │   ├── requirements.txt    # Gateway dependencies
│   │   ├── .env.example        # Gateway environment reference
│   │   ├── static/
│   │   │   └── style.css       # Premium CSS styling
│   │   └── templates/
│   │       └── index.html      # UI Dashboard
│   ├── ingestion/              # Ingestion Service
│   │   ├── app.py              # Document parser router
│   │   ├── Dockerfile          # Builds parser container image
│   │   ├── requirements.txt    # Parser dependencies
│   │   └── .env.example        # Ingestion environment reference
│   ├── prep-embed/             # Preprocessing & Embedding Service
│   │   ├── app.py              # Cleaning, split, and embed logic
│   │   ├── Dockerfile          # Builds embedding container image
│   │   ├── requirements.txt    # Embedding dependencies
│   │   └── .env.example        # Prep-embed environment reference
│   └── vectorstore/            # Vector API Service
│       ├── app.py              # Vector DB router
│       ├── Dockerfile          # Builds vector API container image
│       ├── requirements.txt    # Vector API dependencies
│       └── .env.example        # Vector API environment reference
```

---

## 16. API Specifications

### Gateway Service

#### `GET /`
*   **Description**: Renders the frontend web dashboard.
*   **Status Codes**: `200 OK`

#### `POST /api/upload`
*   **Description**: Uploads files to process and index.
*   **Request Type**: Multipart Form
*   **Payload**: `files: List[File]`
*   **Response**: `200 OK`
    ```json
    {
      "message": "Successfully uploaded, preprocessed, and indexed 1 file(s)",
      "files": ["lecture.pdf"],
      "total_chunks": 12,
      "errors": []
    }
    ```
*   **Status Codes**: `200 OK`, `400 Bad Request`, `500 Internal Server Error`

#### `POST /api/query`
*   **Description**: Queries the session index.
*   **Request Type**: `application/json`
*   **Request Body**:
    ```json
    {
      "query": "What is machine learning?",
      "top_k": 5
    }
    ```
*   **Response**: `200 OK`
    ```json
    {
      "query": "What is machine learning?",
      "summary": "Machine learning is a subset of artificial intelligence...",
      "sources": [{"name": "lecture.pdf", "relevance": 92.4}],
      "relevant_chunks": [
        {
          "text": "Machine learning focuses on training algorithms...",
          "source": "lecture.pdf",
          "similarity": 0.924
        }
      ],
      "is_relevant": true
    }
    ```
*   **Status Codes**: `200 OK`, `400 Bad Request`, `500 Internal Server Error`

#### `DELETE /api/session`
*   **Description**: Wipes the current user's session data and deletes their vectors from Qdrant.
*   **Response**: `200 OK`
    ```json
    {
      "message": "Session and all associated vectors cleared successfully."
    }
    ```
*   **Status Codes**: `200 OK`

---

### Ingestion Service

#### `POST /upload`
*   **Description**: Parses text from an uploaded file.
*   **Request Type**: Multipart Form
*   **Payload**: `file: File`
*   **Response**: `200 OK`
    ```json
    {
      "filename": "document.txt",
      "documents": [
        {
          "page_content": "Raw document content...",
          "metadata": {
            "source": "document.txt"
          }
        }
      ]
    }
    ```
*   **Status Codes**: `200 OK`, `400 Bad Request`

---

### Prep-Embed Service

#### `POST /preprocess-embed`
*   **Description**: Cleans, chunks, and embeds text documents.
*   **Request Type**: `application/json`
*   **Request Body**:
    ```json
    {
      "documents": [
        {
          "page_content": "Raw text to process...",
          "metadata": {
            "source": "document.txt",
            "session_id": "session-uuid"
          }
        }
      ],
      "chunk_size": 1000,
      "chunk_overlap": 200
    }
    ```
*   **Response**: `200 OK`
    ```json
    {
      "chunks": [
        {
          "page_content": "cleaned text chunk...",
          "metadata": {
            "source": "document.txt",
            "session_id": "session-uuid",
            "chunk_index": 0
          },
          "embedding": [0.032, -0.012, ..., 0.124]
        }
      ]
    }
    ```
*   **Status Codes**: `200 OK`, `500 Internal Server Error`

---

### Vector API Service

#### `POST /vectors`
*   **Description**: Inserts vectors into the shared Qdrant collection.
*   **Request Type**: `application/json`
*   **Request Body**:
    ```json
    {
      "session_id": "session-uuid",
      "chunks": [
        {
          "page_content": "chunk content...",
          "metadata": {
            "source": "document.txt",
            "chunk_index": 0
          },
          "embedding": [0.032, -0.012, ..., 0.124]
        }
      ]
    }
    ```
*   **Response**: `200 OK`
    ```json
    {
      "message": "Successfully indexed chunks",
      "total_indexed_chunks": 120
    }
    ```
*   **Status Codes**: `200 OK`, `500 Internal Server Error`

---

## 17. Technologies Selection Matrix

| Component | Technology Selected | Purpose | Reasons | Alternatives |
| :--- | :--- | :--- | :--- | :--- |
| **API Gateway** | Flask | Orchestration & UI | Simple routing, minimal footprint, robust session support. | FastAPI, Django |
| **Microservice Framework** | FastAPI | Backend APIs | Fast execution, built-in async support, automatic OpenAPI docs. | Flask, Express.js |
| **Vector DB** | Qdrant | Vector Storage | Native metadata payloads, boolean filters, persistent storage. | FAISS, Pinecone |
| **Embeddings** | `all-MiniLM-L6-v2` | Text Encoding | Lightweight (80MB), fast CPU execution, 384 dimensions. | BGE-Large, OpenAI |
| **Orchestrator** | Docker Compose | Multi-container setups | Easy local builds, shared bridge network, persistent volume mounts. | Kubernetes |
| **Cloud Hosting** | Azure Container Apps | Cloud Deployment | Serverless scaling, simplified networking, mounts Azure Files. | Azure AKS, VM |

---

## 18. Local Setup & Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/RAG-Pipeline-using-Langchain.git
cd RAG-Pipeline-using-Langchain
```

### Step 2: Configure Environment Variables
Create a `.env` file in the project root:
```env
GROQ_API_KEY=gsk_your_actual_groq_api_key
FLASK_SECRET_KEY=generate_a_random_secure_string
```

### Step 3: Run the Application
Start the multi-container application using Docker Compose:
```bash
docker compose up --build
```

### Step 4: Verify the Services
Verify the container healthchecks are passing:
```bash
docker ps
```
The status column should display `(healthy)` for each service:
*   `rag-gateway` at `http://localhost:5000`
*   `rag-ingestion` at `http://localhost:8002`
*   `rag-preembed` at `http://localhost:8000`
*   `rag-vectorapi` at `http://localhost:8001`
*   `qdrant` at `http://localhost:6333`

### Step 5: Test the Pipeline
1. Open `http://localhost:5000` in your browser.
2. Upload a sample document (e.g., a PDF or TXT file).
3. Submit a query. The app will retrieve context from the document and return an answer.
4. Click **Clear Session** to wipe the context and verify the session resets.
