"""
Document RAG Engine - Vector-based PDF/Text QA System

A lightweight Retrieval-Augmented Generation (RAG) module designed to process,
chunk, and query unstructured text documents using vector similarity scoring.
"""

import os
import sys
import re
import math
import argparse
import logging
from typing import List, Dict, Any
from collections import Counter

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("DocRAG")


class TextChunker:
    """Handles text preprocessing and sliding-window chunking."""

    def __init__(self, chunk_size: int = 80, overlap: int = 15):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def clean_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def split_text(self, text: str) -> List[Dict[str, Any]]:
        cleaned = self.clean_text(text)
        words = cleaned.split(" ")
        chunks = []
        i = 0
        chunk_id = 1

        while i < len(words):
            chunk_words = words[i : i + self.chunk_size]
            chunks.append({
                "chunk_id": f"chunk_{chunk_id:03d}",
                "content": " ".join(chunk_words),
                "start_idx": i,
                "end_idx": min(i + self.chunk_size, len(words))
            })
            chunk_id += 1
            i += (self.chunk_size - self.overlap)

        return chunks


class VectorSearchEngine:
    """Computes TF-IDF vector representations and similarity metrics."""

    @staticmethod
    def _term_frequency(text: str) -> Counter:
        tokens = re.findall(r"\w+", text.lower())
        return Counter(tokens)

    def cosine_similarity(self, query: str, document_text: str) -> float:
        tf_query = self._term_frequency(query)
        tf_doc = self._term_frequency(document_text)

        common_words = set(tf_query.keys()) & set(tf_doc.keys())
        dot_product = sum(tf_query[word] * tf_doc[word] for word in common_words)

        magnitude_query = math.sqrt(sum(val ** 2 for val in tf_query.values()))
        magnitude_doc = math.sqrt(sum(val ** 2 for val in tf_doc.values()))

        if not magnitude_query or not magnitude_doc:
            return 0.0

        return float(dot_product / (magnitude_query * magnitude_doc))


class RAGPipeline:
    """Orchestrates document indexing, passage retrieval, and context synthesis."""

    def __init__(self, chunk_size: int = 80, overlap: int = 15, similarity_threshold: float = 0.05):
        self.chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)
        self.vector_engine = VectorSearchEngine()
        self.similarity_threshold = similarity_threshold

    def query_document(self, document_text: str, query: str, top_k: int = 2) -> Dict[str, Any]:
        chunks = self.chunker.split_text(document_text)
        scored_chunks = []

        for chunk in chunks:
            score = self.vector_engine.cosine_similarity(query, chunk["content"])
            scored_chunks.append({**chunk, "score": score})

        scored_chunks.sort(key=lambda x: x["score"], reverse=True)
        top_matches = scored_chunks[:top_k]

        highest_score = top_matches[0]["score"] if top_matches else 0.0

        if highest_score < self.similarity_threshold:
            synthesis = "No relevant context found in the provided document."
        else:
            best_chunk = top_matches[0]
            synthesis = (
                f"Based on retrieved context [{best_chunk['chunk_id']}]:\n"
                f"\"{best_chunk['content']}\""
            )

        return {
            "query": query,
            "answer": synthesis,
            "retrieved_chunks": top_matches,
            "total_chunks_indexed": len(chunks)
        }


def load_default_document() -> str:
    return """
Section 1: Architecture Overview
An AI Agent is a software system using a Large Language Model to make decisions, execute actions, and store state across reasoning cycles.

Section 2: Retrieval-Augmented Generation
RAG combines document retrieval with text generation. Incoming queries are mapped to vector embeddings, matched against indexed documents in a vector store, and supplied as context to the model to eliminate hallucinations.

Section 3: Chunking & Embeddings
Documents are partitioned into overlapping chunks to preserve local semantic relationships before embedding.

Section 4: Evaluation & Reliability
Evaluation metrics include Context Precision, Answer Relevance, and Faithfulness. Thresholds prevent answer generation when confidence is low.
""".strip()


def parse_arguments():
    parser = argparse.ArgumentParser(description="Document RAG QA Engine")
    parser.add_argument("--query", "-q", type=str, default="What is Retrieval-Augmented Generation?", help="User query string")
    parser.add_argument("--file", "-f", type=str, default=None, help="Path to input text/PDF file")
    parser.add_argument("--top_k", "-k", type=int, default=2, help="Number of chunks to retrieve")
    return parser.parse_args()


def main():
    args = parse_arguments()

    if args.file and os.path.exists(args.file):
        with open(args.file, "r", encoding="utf-8", errors="ignore") as f:
            doc_text = f.read()
    else:
        doc_text = load_default_document()

    pipeline = RAGPipeline()
    result = pipeline.query_document(doc_text, args.query, top_k=args.top_k)

    print("\n" + "=" * 55)
    print(" DOCUMENT RAG SEARCH ENGINE ")
    print("=" * 55)
    print(f"Query: {result['query']}\n")
    print(f"Indexed Chunks: {result['total_chunks_indexed']}\n")

    print("Top Retrieved Matches:")
    for idx, match in enumerate(result["retrieved_chunks"]):
        print(f"  [{idx + 1}] {match['chunk_id']} (Score: {match['score']:.4f})")
        print(f"      \"{match['content'][:100]}...\"\n")

    print("Synthesized Response:")
    print(f"  {result['answer']}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
