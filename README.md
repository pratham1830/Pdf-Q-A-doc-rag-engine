# Document RAG QA Engine

A lightweight Python implementation of a Retrieval-Augmented Generation (RAG) search pipeline for structured and unstructured document querying.

## Features
- **Text Chunking Pipeline:** Sliding-window character/word tokenizer with adjustable overlap to preserve semantic context.
- **Vector Search Engine:** TF-IDF vectorization and cosine similarity scoring for passage retrieval.
- **Similarity Threshold Guardrails:** Prevents hallucinated responses when low-relevance passages are retrieved.

## Usage
Run the search engine with default sample data:
```bash
python3 main.py --query "What is Retrieval-Augmented Generation?"
```

Query a custom text document:
```bash
python3 main.py --file path/to/document.txt --query "Explain vector embeddings"
```

## Structure
```
.
├── main.py       # Core RAG pipeline, chunker, and search engine
└── README.md     # Project documentation
```
