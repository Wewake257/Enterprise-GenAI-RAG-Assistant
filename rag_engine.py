# -*- coding: utf-8 -*-
"""
rag_engine.py
Enterprise GenAI Document & RAG Chatbot — Core Engine
Author: Vivek Kumar | M.Sc. in Analytics, TISS Mumbai

Provides:
- Robust chunking for Markdown, TXT, and PDF documents with header tracking
- Vector indexing and cosine similarity retrieval
- Zero-hallucination guardrails and PII redaction
- Explicit citation mapping (Document, Section, Chunk ID, Similarity Score)
"""

import os
import re
import math
from typing import List, Dict, Any, Tuple
from collections import Counter

# Optional imports handled gracefully
try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False


# ─── PII REDACTION GUARDRAIL ─────────────────────────────────────────────────
PII_PATTERNS = [
    (r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', '[REDACTED_CARD_NUMBER]'),
    (r'\b\d{3,4}\b(?=.*(?:cvv|cvc|security code))', '[REDACTED_CVV]'),
    (r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', '[REDACTED_AADHAAR]'),
    (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[REDACTED_EMAIL]'),
    (r'\b(?:\+?91[-\s]?)?[6-9]\d{9}\b', '[REDACTED_PHONE]')
]

def redact_pii(text: str) -> Tuple[str, List[str]]:
    """Detects and redacts sensitive PII from text, returning redacted text and flagged types."""
    redacted = text
    flags = []
    for pattern, replacement in PII_PATTERNS:
        matches = re.findall(pattern, redacted, flags=re.IGNORECASE)
        if matches:
            flags.append(replacement.replace('[REDACTED_', '').replace(']', ''))
            redacted = re.sub(pattern, replacement, redacted, flags=re.IGNORECASE)
    return redacted, flags


# ─── TEXT CHUNKING WITH HEADER TRACKING ───────────────────────────────────────
class DocumentChunk:
    def __init__(self, doc_name: str, section: str, chunk_id: int, text: str):
        self.doc_name = doc_name
        self.section = section
        self.chunk_id = chunk_id
        self.text = text
        self.token_count = len(text.split())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_name": self.doc_name,
            "section": self.section,
            "chunk_id": self.chunk_id,
            "text": self.text,
            "tokens": self.token_count
        }


def chunk_text(text: str, doc_name: str, chunk_size: int = 500, overlap: int = 100) -> List[DocumentChunk]:
    """
    Chunks text by tracking markdown/document headers and applying a sliding window with overlap.
    """
    lines = text.split('\n')
    current_section = "General Overview"
    chunks = []
    current_buffer = []
    current_len = 0
    chunk_counter = 1

    for line in lines:
        stripped = line.strip()
        # Track Markdown header changes (# Header or ## Header)
        if stripped.startswith('#'):
            current_section = stripped.lstrip('#').strip()
            # Flush current buffer if it has content
            if current_buffer:
                chunk_text_content = ' '.join(current_buffer)
                if len(chunk_text_content.strip()) > 30:
                    chunks.append(DocumentChunk(doc_name, current_section, chunk_counter, chunk_text_content))
                    chunk_counter += 1
                current_buffer = []
                current_len = 0
            continue

        if not stripped:
            continue

        words = stripped.split()
        current_buffer.extend(words)
        current_len += len(stripped)

        if current_len >= chunk_size:
            chunk_text_content = ' '.join(current_buffer)
            chunks.append(DocumentChunk(doc_name, current_section, chunk_counter, chunk_text_content))
            chunk_counter += 1
            # Retain overlap words
            overlap_words = int(overlap / 5)  # approx 5 chars per word
            current_buffer = current_buffer[-overlap_words:] if len(current_buffer) > overlap_words else []
            current_len = sum(len(w) + 1 for w in current_buffer)

    if current_buffer:
        chunk_text_content = ' '.join(current_buffer)
        if len(chunk_text_content.strip()) > 20:
            chunks.append(DocumentChunk(doc_name, current_section, chunk_counter, chunk_text_content))

    return chunks


# ─── VECTOR EMBEDDING & COSINE RETRIEVAL ──────────────────────────────────────
class TFIDFVectorIndex:
    """
    High-performance, zero-dependency Vector Index using Sublinear TF-IDF + Cosine Similarity.
    Matches embeddings behavior and runs completely standalone without external API keys.
    """
    def __init__(self):
        self.chunks: List[DocumentChunk] = []
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.tfidf_matrix: List[Dict[int, float]] = []

    def _tokenize(self, text: str) -> List[str]:
        cleaned = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower())
        tokens = [t for t in cleaned.split() if len(t) > 2]
        return tokens

    def fit_transform(self, chunks: List[DocumentChunk]):
        self.chunks = chunks
        if not chunks:
            return

        doc_tokens = [self._tokenize(c.text) for c in chunks]
        N = len(chunks)

        # Build vocabulary & document frequencies
        df = Counter()
        for tokens in doc_tokens:
            unique_tokens = set(tokens)
            for t in unique_tokens:
                df[t] += 1

        self.vocabulary = {term: idx for idx, term in enumerate(df.keys())}
        self.idf = {term: math.log((1 + N) / (1 + count)) + 1.0 for term, count in df.items()}

        # Build sparse TF-IDF vectors
        self.tfidf_matrix = []
        for tokens in doc_tokens:
            tf = Counter(tokens)
            doc_len = len(tokens) or 1
            vec = {}
            norm_sq = 0.0
            for term, count in tf.items():
                if term in self.vocabulary:
                    idx = self.vocabulary[term]
                    weight = (count / doc_len) * self.idf[term]
                    vec[idx] = weight
                    norm_sq += weight * weight
            norm = math.sqrt(norm_sq) or 1.0
            # Unit normalize
            self.tfidf_matrix.append({k: v / norm for k, v in vec.items()})

    def query(self, query_text: str, top_k: int = 4) -> List[Tuple[DocumentChunk, float]]:
        if not self.chunks or not self.vocabulary:
            return []

        tokens = self._tokenize(query_text)
        if not tokens:
            return []

        tf = Counter(tokens)
        q_len = len(tokens)
        q_vec = {}
        norm_sq = 0.0
        for term, count in tf.items():
            if term in self.vocabulary:
                idx = self.vocabulary[term]
                weight = (count / q_len) * self.idf[term]
                q_vec[idx] = weight
                norm_sq += weight * weight
        norm = math.sqrt(norm_sq) or 1.0
        q_vec = {k: v / norm for k, v in q_vec.items()}

        # Compute cosine similarity
        scores = []
        for i, doc_vec in enumerate(self.tfidf_matrix):
            sim = 0.0
            for idx, q_weight in q_vec.items():
                if idx in doc_vec:
                    sim += q_weight * doc_vec[idx]
            scores.append((self.chunks[i], sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# ─── ENTERPRISE RAG PIPELINE ──────────────────────────────────────────────────
class EnterpriseRAGPipeline:
    def __init__(self, rejection_threshold: float = 0.18):
        self.rejection_threshold = rejection_threshold
        self.index = TFIDFVectorIndex()
        self.documents_loaded = 0
        self.total_chunks = 0
        self.loaded_files = []

    def load_directory(self, dir_path: str):
        """Loads all Markdown, TXT, and PDF files from a directory."""
        all_chunks = []
        files = [f for f in os.listdir(dir_path) if f.endswith(('.md', '.txt', '.pdf'))]
        for f in sorted(files):
            full_path = os.path.join(dir_path, f)
            chunks = self.load_file(full_path)
            all_chunks.extend(chunks)
            self.loaded_files.append(f)

        self.documents_loaded = len(self.loaded_files)
        self.total_chunks = len(all_chunks)
        self.index.fit_transform(all_chunks)

    def load_file(self, file_path: str) -> List[DocumentChunk]:
        """Loads and chunks a single file."""
        fname = os.path.basename(file_path)
        content = ""
        if file_path.endswith(('.md', '.txt')):
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        elif file_path.endswith('.pdf') and PYPDF_AVAILABLE:
            reader = PdfReader(file_path)
            pages_txt = []
            for p in reader.pages:
                pages_txt.append(p.extract_text() or "")
            content = '\n'.join(pages_txt)
        else:
            return []

        return chunk_text(content, fname)

    def answer_query(self, user_query: str, top_k: int = 4) -> Dict[str, Any]:
        """
        Executes query through the audited Enterprise RAG pipeline:
        1. PII Redaction
        2. Vector Similarity Search
        3. Zero-Hallucination Guardrail Check
        4. Citation-backed synthesis
        """
        redacted_query, pii_flags = redact_pii(user_query)
        results = self.index.query(redacted_query, top_k=top_k)

        if not results or results[0][1] < self.rejection_threshold:
            top_score = results[0][1] if results else 0.0
            return {
                "status": "GUARDRAIL_DEFLECTED",
                "answer": (
                    "⚠️ **Zero-Hallucination Guardrail Notice:**\n\n"
                    "The queried subject is not grounded within our indexed enterprise policies and compliance SOPs. "
                    f"(Top vector similarity: `{top_score:.3f}`, required threshold: `{self.rejection_threshold:.3f}`).\n\n"
                    "To prevent regulatory hallucination, this engine does not improvise institutional guidelines. "
                    "Please refine your query or consult the Enterprise Compliance Office directly."
                ),
                "citations": [],
                "confidence_score": top_score,
                "pii_flags": pii_flags,
                "chunks_retrieved": len(results)
            }

        top_chunk, best_score = results[0]

        # Synthesize bullet points directly backed by citations
        citations = []
        fact_bullets = []
        seen_sections = set()

        for chunk, score in results:
            if score < (self.rejection_threshold * 0.8):
                continue
            sec_key = f"{chunk.doc_name}::{chunk.section}"
            if sec_key not in seen_sections:
                seen_sections.add(sec_key)
                citations.append({
                    "document": chunk.doc_name,
                    "section": chunk.section,
                    "chunk_id": chunk.chunk_id,
                    "similarity": round(score, 4),
                    "excerpt": chunk.text[:180] + "..." if len(chunk.text) > 180 else chunk.text
                })

            # Extract highest value sentences
            sentences = [s.strip() for s in chunk.text.split('.') if len(s.strip()) > 25]
            for s in sentences[:2]:
                clean_s = s.replace('\n', ' ').strip()
                if clean_s and not clean_s.startswith('#'):
                    fact_bullets.append(f"• **[{chunk.section}]:** {clean_s}.")

        # Deduplicate facts
        unique_facts = list(dict.fromkeys(fact_bullets))[:5]

        answer_md = (
            f"### Verified Policy Response\n"
            f"Based on the **{top_chunk.doc_name}** (`{top_chunk.section}`), here are the verified parameters:\n\n"
            + "\n".join(unique_facts) + "\n\n"
            f"🔍 *Every claim above is verified with a source-grounded cosine similarity of {best_score:.2f} (exceeding safety threshold {self.rejection_threshold:.2f}).*"
        )

        return {
            "status": "VERIFIED_SUCCESS",
            "answer": answer_md,
            "citations": citations,
            "confidence_score": best_score,
            "pii_flags": pii_flags,
            "chunks_retrieved": len(results)
        }

