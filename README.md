# 🔍 Hybrid Retriever — Combining Dense & Sparse Retrieval with LangChain

A RAG (Retrieval-Augmented Generation) pipeline that combines **dense** (semantic) and **sparse** (keyword-based) retrieval using LangChain's `EnsembleRetriever` for more accurate and robust document retrieval.

---

## 📌 Overview

Traditional retrieval systems rely on either:
- **Dense retrieval** — embedding-based similarity search (e.g., FAISS + HuggingFace)
- **Sparse retrieval** — keyword matching (e.g., BM25)

This project **combines both** into a hybrid retriever, leveraging the strengths of each approach, then feeds the retrieved context into an LLM to answer user queries.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────┐
│      Hybrid Retriever       │
│  ┌─────────┐ ┌───────────┐  │
│  │  FAISS  │ │   BM25    │  │
│  │ (Dense) │ │ (Sparse)  │  │
│  │  70%    │ │   30%     │  │
│  └─────────┘ └───────────┘  │
└──────────────┬──────────────┘
               │
               ▼
        Retrieved Docs
               │
               ▼
     Prompt Template + LLM
               │
               ▼
          Final Answer
```

---

## 🚀 Installation

```bash
pip install -U langchain langchain-core langchain-huggingface langchain-community faiss-cpu rank-bm25
pip install langchain-classic
```

---

## 📂 Project Structure

```
hybrid-retriever/
│
├── hybrid_retriever.py      # Dense + Sparse retriever setup
├── rag_pipeline.py          # Full RAG chain with LLM
└── README.md
```

---

## ⚙️ How It Works

### 1. Dense Retriever (FAISS + HuggingFace)
Uses the `all-MiniLM-L6-v2` embedding model to convert documents into vectors and retrieve semantically similar results.

```python
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
dense_vectorstore = FAISS.from_documents(docs, embedding_model)
dense_retriever = dense_vectorstore.as_retriever()
```

### 2. Sparse Retriever (BM25)
Uses BM25 keyword-based retrieval to find lexically relevant documents.

```python
sparse_retriever = BM25Retriever.from_documents(docs)
sparse_retriever.k = 3
```

### 3. Ensemble (Hybrid) Retriever
Combines both retrievers with weighted scores.

```python
hybrid_retriever = EnsembleRetriever(
    retrievers=[dense_retriever, sparse_retriever],
    weights=[0.7, 0.3]
)
```

### 4. RAG Pipeline
Feeds retrieved documents into an LLM via a prompt template.

```python
rag_chain = (
    {
        "context": (lambda x: x["input"]) | hybrid_retriever | format_docs,
        "input": lambda x: x["input"]
    }
    | document_chain
)

response = rag_chain.invoke({"input": "How can I build an app using LLMs?"})
print(response)
```

---

## 🧪 Example Output

```
✅ Answer:
 You can build an app using LLMs with LangChain, which provides tools and
 retrievers to develop agentic AI applications...

📄 Source Documents:
Doc 1: LangChain helps build LLM applications.
Doc 2: Langchain can be used to develop agentic ai application.
Doc 3: Langchain has many types of retrievers.
```

---

## 🛠️ Tech Stack

| Component        | Tool / Library                    |
|-----------------|-----------------------------------|
| Dense Retrieval  | FAISS + HuggingFace Embeddings    |
| Sparse Retrieval | BM25 (`rank-bm25`)                |
| Hybrid Retrieval | LangChain `EnsembleRetriever`     |
| LLM              | OpenAI GPT-3.5-turbo              |
| Framework        | LangChain / LangChain-Core        |

---

## 📋 Requirements

- Python 3.9+
- OpenAI API key (set as environment variable `OPENAI_API_KEY`)

```bash
export OPENAI_API_KEY="your-api-key-here"
```

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

[MIT](https://choosealicense.com/licenses/mit/)
