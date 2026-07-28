# Enterprise Session-Based RAG Application: Technical Architecture & Runbook

This document serves as the comprehensive architectural specification, operational runbook, and system design blueprint for the **Enterprise Session-Based RAG (Retrieval-Augmented Generation) Application**. 

---

## PROJECT CONTEXT & TECH STACK
- **Project Name:** Session-Based RAG Microservices Pipeline
- **Cloud Provider:** Microsoft Azure
- **Container Registry:** Azure Container Registry (ACR) / Docker Hub
- **Container Hosting:** Azure Container Apps (ACA) - Serverless Consumption Tier
- **Networking:** Azure Virtual Network (VNet), ACA Internal Ingress (Envoy Proxy)
- **Database / Storage:** Qdrant Cloud API (Managed Vector Database)
- **Large Language Model (LLM):** Meta Llama-3 (Served via Groq API)
- **Microservices Involved:**
  1. **Gateway Service (`rag-gateway`)**: The public-facing entry point. Handles user sessions, request orchestration, and final LLM prompt generation.
  2. **Document Ingestion Service (`rag-ingestion`)**: The document processing engine. Receives binary files, extracts raw text using PyMuPDF, and splits text into semantic chunks.
  3. **Embedding AI Engine (`rag-preembed`)**: The machine learning service. Loads HuggingFace models (`all-MiniLM-L6-v2`) entirely in CPU RAM to convert text chunks into 384-dimensional mathematical vectors.
  4. **Vector Storage Proxy (`rag-vectorapi`)**: The database integration layer. Securely communicates with the external Qdrant Cloud cluster, handling point insertion, payload metadata tagging, and isolated similarity searches.

---

## SECTION 1: CONTAINER COST MANAGEMENT & LIFECYCLE

### 1. Zero-Cost Idle Configuration (Scale to 0)
The application utilizes Azure Container Apps (ACA) running on the Serverless Consumption profile. This allows the compute resources to aggressively scale down to zero when no HTTP requests are actively being processed, eliminating idle compute charges.

**How Scale-to-Zero Works:**
Azure Container Apps uses **KEDA** (Kubernetes Event-driven Autoscaling) under the hood. The default HTTP scaler monitors incoming web traffic. When requests arrive at the Envoy ingress proxy, KEDA detects the load and instantly provisions a replica (Cold Start). 

**CLI Configuration for Scale-to-Zero:**
To enforce that a container scales down to 0 and scales up to a maximum of 10 replicas under heavy load, use the following Azure CLI command:

```bash
# Apply Scale-to-Zero rules on the Gateway service
az containerapp update \
  --name rag-gateway \
  --resource-group RAGPipelineRG \
  --min-replicas 0 \
  --max-replicas 10
```

**Understanding Cold Starts:**
- **Cold Start:** When replicas are at `0`, the first incoming HTTP request will experience a latency penalty (typically 3-8 seconds) while Azure pulls the Docker image and initializes the Python/FastAPI environment.
- **Warm Instances:** Once at least 1 replica is running, subsequent requests are processed instantly (milliseconds). If traffic drops to zero for approximately 5-10 minutes, KEDA automatically terminates the replica.

### 2. Container Management CLI Cheat Sheet

**Check Active Container Replicas:**
```bash
az containerapp replica list \
  --name rag-gateway \
  --resource-group RAGPipelineRG \
  --output table
```

**Stream Real-Time Container Logs:**
```bash
# Essential for tracing 500 Internal Server Errors
az containerapp logs show \
  --name rag-gateway \
  --resource-group RAGPipelineRG \
  --follow
```

**Force Stop / Pause a Service:**
If you want to completely disable a service (e.g., during maintenance or to guarantee zero billing), you deactivate its active revision:
```bash
az containerapp revision deactivate \
  --revision <revision-name> \
  --resource-group RAGPipelineRG \
  --name rag-gateway
```

**Manually Restart / Wake-Up:**
```bash
az containerapp revision restart \
  --revision <revision-name> \
  --resource-group RAGPipelineRG \
  --name rag-gateway
```

---

## SECTION 2: AZURE CONTAINER REGISTRY (ACR) & DEPLOYMENT PIPELINE

### 1. Build & Push Workflow
To ensure that code changes on local development environments (like Kali Linux) are safely transported to the Azure cloud, we utilize an ACR-based Docker deployment pipeline.

**Step 1: Authenticate Local Docker Client**
```bash
# Log in to Azure CLI
az login

# Authenticate Docker daemon with Azure Container Registry
az acr login --name prathamragregistry
```

**Step 2: Build the Container Images**
```bash
# Build the Gateway image from the local Dockerfile
docker build -t prathamragregistry.azurecr.io/rag-gateway:latest ./services/gateway
```
*Note: In an enterprise CI/CD pipeline (e.g., GitHub Actions), images are tagged using Git Commit SHAs (e.g., `:v1.0.0-a1b2c3d`) rather than `:latest` to ensure immutability and allow for safe rollbacks.*

**Step 3: Push to ACR**
```bash
# Transmit the layered image over HTTPS to Azure
docker push prathamragregistry.azurecr.io/rag-gateway:latest
```

**Step 4: Deploy to Container Apps**
```bash
az containerapp create \
  --name rag-gateway \
  --resource-group RAGPipelineRG \
  --environment ragEnv \
  --image prathamragregistry.azurecr.io/rag-gateway:latest \
  --target-port 5000 \
  --ingress external \
  --registry-server prathamragregistry.azurecr.io
```

### 2. Security & Configuration
By default, Azure Container Registry prevents anonymous image pulls. 
- **Admin Credentials:** For small-scale deployments, the ACR Admin User is enabled (`az acr update -n prathamragregistry --admin-enabled true`). Azure Container Apps securely injects these credentials as hidden secrets.
- **Enterprise Best Practice (Managed Identity):** In a strict production environment, Admin Credentials are disabled. Instead, a System-Assigned Managed Identity is attached to the Container App, granting it explicit `AcrPull` Role-Based Access Control (RBAC) permissions to the registry without managing passwords.

---

## SECTION 3: ARCHITECTURE & VIRTUAL NETWORK (VNet) ROUTING

### 1. Network Flow & Routing
The system is built on a **Zero-Trust Network Architecture**. 

1. **Public Ingress:** The `rag-gateway` is the **only** microservice provisioned with an External Ingress (`--ingress external`). Azure provisions a public IP address, attaches an Envoy Proxy, and automatically generates a valid TLS (HTTPS) certificate.
2. **Private Subnet (Internal Ingress):** The three backend services (`rag-ingestion`, `rag-preembed`, `rag-vectorapi`) are deployed with Internal Ingress (`--ingress internal`). They physically cannot be accessed from the public internet. 
3. **Internal Routing:** Azure Container Apps manages a hidden internal Virtual Network (VNet). The backend services are assigned internal Fully Qualified Domain Names (FQDNs), taking the shape of: 
   `rag-ingestion.internal.<environment-id>.southeastasia.azurecontainerapps.io`.

### 2. Service-to-Service Communication
The Gateway orchestrates the pipeline by executing synchronous REST (HTTP/1.1) calls to the internal services.
- **Internal DNS Resolution:** Azure's internal DNS automatically resolves the `.internal.` domains to the private IP addresses of the backend Envoy proxies.
- **Resiliency:** The Python `requests` library in the Gateway is wrapped with basic retry logic to handle momentary network partitions or Cold Start timeouts.

---

## SECTION 4: MULTI-TENANCY & USER DATA ISOLATION

### 1. Data Security & Privacy
Because this is a multi-user, session-based RAG application, strictly isolating one user's documents from another's is the most critical security requirement.

**Logical Separation Strategy (Metadata Payload Filtering):**
Instead of spinning up a separate Qdrant collection (table) for every user—which would consume massive cloud resources—we use **Shared-Collection Logical Isolation**.

1. **Session UUID Injection:** When a user opens the web application, the Gateway generates a cryptographically secure UUID (`uuid.uuid4()`) and sets it as an HTTP-only browser cookie (`session_id`).
2. **Data Propagation:** This `session_id` acts as the user's primary identity. The Gateway passes this UUID in the JSON body of every internal microservice request.
3. **Vector Tagging:** When the Vector API saves embeddings to Qdrant, it forcefully attaches a JSON Payload: `{"session_id": "<the-uuid>"}`.
4. **Isolated Search:** When the user queries the LLM, the Vector API performs a Vector Similarity Search but attaches a **strict pre-filter**:
   ```json
   "filter": {
     "must": [{"key": "session_id", "match": {"value": "<the-uuid>"}}]
   }
   ```
   **Security Guarantee:** The Qdrant engine filters the search space at the database index level. It is mathematically impossible for User A to retrieve vectors uploaded by User B.

### 2. Ephemeral Lifecycle
When a user clicks "Clear Session" (or the session expires), the Vector API fires a `DELETE` request to Qdrant, targeting all points containing the user's `session_id`. Because documents are strictly temporary, no permanent user data is retained, drastically minimizing data liability and storage costs.

---

## SECTION 5: MICROSERVICES SPECIFICATION & API CATALOG

### 1. Gateway Service (`rag-gateway`)
- **Role:** Orchestrator, Frontend UI renderer, and LLM Caller.
- **Architecture:** Python Flask application rendering HTML/Jinja2 templates.
- **Dependencies:** Groq API (External), Ingestion (Internal), Pre-Embed (Internal), VectorAPI (Internal).

**Key Endpoints:**
- `POST /upload`: Receives multi-part form data (PDF), proxies bytes to `rag-ingestion`.
- `POST /query`: Receives user text query, calls `rag-preembed` for vectors, queries `rag-vectorapi` for context, constructs the LLM prompt, and yields a Server-Sent Events (SSE) stream back to the UI.

### 2. Document Ingestion Service (`rag-ingestion`)
- **Role:** File parsing and text chunking.
- **Architecture:** Python FastAPI.
- **Dependencies:** `PyMuPDF` for fast PDF extraction.

**API Specification:**
- **Endpoint:** `POST /upload`
- **Request Body (Multipart):** `file: (application/pdf, binary bytes)`
- **Internal Logic:** Loads PDF bytes into memory. Extracts text page by page. Uses `RecursiveCharacterTextSplitter` to divide text into 1000-character chunks with a 200-character overlap to preserve semantic context across paragraph breaks.
- **Response Body (200 OK):**
  ```json
  {
    "chunks": [
      {
        "page_content": "The architecture of a neural network involves...",
        "metadata": {"document_name": "AI_Paper.pdf", "page": 1, "chunk_index": 0}
      }
    ]
  }
  ```

### 3. Pre-Embed Service (`rag-preembed`)
- **Role:** AI Encoding Engine.
- **Architecture:** Python FastAPI running `sentence-transformers`.
- **Dependencies:** Loads `all-MiniLM-L6-v2` into CPU memory on startup.

**API Specification:**
- **Endpoint:** `POST /preprocess-embed`
- **Request Body:**
  ```json
  {
    "chunks": [{"page_content": "text...", "metadata": {}}]
  }
  ```
- **Internal Logic:** Batches text chunks (size=32) and passes them through the Transformer model. Extracts the final hidden state to generate a 384-dimensional dense vector representation.
- **Response Body (200 OK):**
  ```json
  {
    "processed_chunks": [
      {
        "page_content": "text...",
        "metadata": {},
        "embedding": [0.034, -0.12, 0.45, ...] // Length: 384
      }
    ]
  }
  ```

### 4. Vector API Service (`rag-vectorapi`)
- **Role:** Database Integration Proxy.
- **Architecture:** Python FastAPI + `qdrant-client`.
- **Dependencies:** Managed Qdrant Cloud Cluster.

**API Specification:**
- **Endpoint:** `POST /vectors`
- **Request Body:**
  ```json
  {
    "session_id": "550e8400-e29b-41d4-a716-446655440000",
    "chunks": [
      {"page_content": "text...", "metadata": {}, "embedding": [0.034, ...]}
    ]
  }
  ```
- **Internal Logic:** Validates payload. Generates a unique Qdrant UUID for every chunk. Packages the `page_content` and `session_id` into a Qdrant Payload map. Calls the Qdrant Cloud API to `upsert` the points into the `rag_documents_v2` collection.
- **Response Body (201 Created):** `{"message": "Upserted 14 points"}`

---

## SECTION 6: END-TO-END STEP-BY-STEP DATA FLOW (REAL-WORLD EXAMPLE)

### Scenario: User asks "What is K-Means Clustering?" based on an uploaded document.

**Hop 1: User ➔ Gateway**
- **Action:** User types the query in the UI and hits Enter.
- **Network Call:** Frontend Javascript executes a `POST /query` fetch request to the public Gateway.
- **Payload:** `{"query": "What is K-Means Clustering?"}`
- **Headers:** `Cookie: session=eyJzZXNzaW9uX2lkIjoiMTIzNC1hYmNkIn0...`

**Hop 2: Gateway ➔ Pre-Embed Service**
- **Action:** Gateway extracts the query string and needs its vector equivalent to perform a semantic search.
- **Network Call:** `POST https://rag-preembed.internal.../embed-query`
- **Payload:** `{"query": "What is K-Means Clustering?"}`
- **Response (200 OK):** `{"embedding": [0.11, -0.05, 0.33, ...]}`

**Hop 3: Gateway ➔ Vector API Service**
- **Action:** Gateway sends the generated vector and the user's isolated `session_id` to search the database.
- **Network Call:** `POST https://rag-vectorapi.internal.../query`
- **Payload:** 
  ```json
  {
    "session_id": "1234-abcd",
    "query_embedding": [0.11, -0.05, 0.33, ...],
    "top_k": 5
  }
  ```
- **Vector API ➔ Qdrant Cloud:** Executes Cosine Distance calculation, strictly filtering by `session_id == "1234-abcd"`.
- **Vector API Response (200 OK):**
  ```json
  {
    "results": [
      {"text": "K-Means is an unsupervised clustering algorithm...", "score": 0.89},
      {"text": "It partitions data into k distinct clusters...", "score": 0.82}
    ]
  }
  ```

**Hop 4: Gateway ➔ Groq LLM API**
- **Action:** Gateway merges the user's original question with the database results to create an injected system prompt.
- **Network Call:** `POST https://api.groq.com/openai/v1/chat/completions`
- **Payload:**
  ```json
  {
    "model": "llama-3.1-8b-instant",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant. Use ONLY this context: K-Means is an unsupervised..."},
      {"role": "user", "content": "What is K-Means Clustering?"}
    ],
    "stream": true
  }
  ```
- **Response (200 OK SSE):** `data: {"choices": [{"delta": {"content": "K-Means"}}]}...`

**Hop 5: Gateway ➔ User**
- **Action:** Gateway yields the streaming response chunks back to the client UI, allowing the user to read the AI's response in real-time as it generates.

---

## SECTION 7: INTERVIEW REHEARSAL & ARCHITECTURE DEFENSE

### The 3-Minute Elevator Pitch
*"For my cloud architecture project, I designed and deployed an enterprise-grade, session-based RAG pipeline on Azure Container Apps. The system is broken down into four stateless microservices: a Public Gateway, a Document Ingestion Engine, an AI Embedding Service, and a Vector DB Proxy. By leveraging Azure's serverless container infrastructure and KEDA, the entire cluster scales to zero when idle, minimizing cloud costs. To guarantee strict multi-tenant data privacy, I implemented a metadata-payload filtering system at the database index layer within a managed Qdrant Cloud cluster. The entire environment is containerized via Docker and deployed through Azure Container Registry, operating within an isolated virtual network to enforce a zero-trust security boundary."*

### Top 5 Interview Questions & Answers

**Q1: "How do you handle scaling and high traffic spikes?"**
**Answer:** "The architecture utilizes Azure Container Apps, which is backed by Kubernetes Event-driven Autoscaling (KEDA). When a massive traffic spike hits the public Gateway, the ingress controller monitors concurrent HTTP connections. If the request queue exceeds a predefined threshold, Azure automatically provisions new container replicas horizontally (up to my defined max limit of 10). Because the backend microservices (like the AI embedding engine) are entirely stateless, they effortlessly scale alongside the gateway without any database locking or state management bottlenecks."

**Q2: "How do you secure inter-service communication?"**
**Answer:** "Only the Orchestration Gateway has a public IP and External Ingress. The backend processing services—Ingestion, Pre-Embed, and the Database Proxy—are configured with Internal Ingress. They reside on an isolated Azure Virtual Network (VNet). An external attacker physically cannot route packets to the AI engine or the database proxy. All internal communication resolves via Azure's internal DNS over a secure, underlying software-defined network."

**Q3: "How do you ensure data isolation between different users?"**
**Answer:** "I implemented a logical separation model using payload index filtering. When a user establishes a session, the Gateway assigns an immutable UUID. This UUID is passed downstream across all microservices and is physically attached to every mathematical vector saved in Qdrant as a metadata payload. When a query is executed, the Vector API enforces a strict pre-filter on that UUID. Because Qdrant maintains a dedicated payload index on that field, the filtering occurs at `O(1)` complexity at the index level, making it both highly performant and mathematically impossible for User A to retrieve User B's contextual embeddings."

**Q4: "Why did you separate the Vector API from the Gateway instead of calling Qdrant directly?"**
**Answer:** "Separation of concerns and blast radius limitation. By abstracting the database into its own Microservice Proxy, the Gateway never holds database credentials. If the Gateway is somehow compromised via a frontend vulnerability, the attacker still cannot arbitrarily manipulate the database schema. Furthermore, this abstraction allows me to easily swap out Qdrant for another vector database (like Pinecone or Milvus) in the future simply by updating the Vector API service, without rewriting any logic in the Gateway or LLM orchestration layers."

**Q5: "How do you manage cloud costs while maintaining high availability?"**
**Answer:** "By strictly adhering to stateless, event-driven design patterns, I deployed the infrastructure on Azure's Consumption Plan. The cluster is configured with `--min-replicas 0`. When user traffic ceases, KEDA gracefully terminates all pods, dropping the compute burn rate to exactly zero. Furthermore, because I offloaded the stateful vector storage to Qdrant Cloud API rather than managing persistent volume claims (PVCs) within Azure, I completely eliminated the fixed overhead costs of maintaining a highly available, replicated storage cluster."
