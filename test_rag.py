# -*- coding: utf-8 -*-
"""
test_rag.py
Automated Verification Suite for Enterprise RAG Pipeline
"""

import os
import sys

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

from rag_engine import EnterpriseRAGPipeline, redact_pii

def run_tests():
    print("=== STARTING ENTERPRISE RAG VERIFICATION TESTS ===")
    
    # 1. Test PII Redaction
    test_pii_query = "My credit card number is 4532 8921 4452 9012 and phone number is 9876543210. What is the policy?"
    redacted_text, flags = redact_pii(test_pii_query)
    assert "[REDACTED_CARD_NUMBER]" in redacted_text, "Failed to redact credit card!"
    assert "[REDACTED_PHONE]" in redacted_text, "Failed to redact phone number!"
    print(f" [PASS] PII Redaction verified: {flags}")

    # 2. Test Document Ingestion & Chunking
    docs_dir = os.path.join(os.path.dirname(__file__), "sample_documents")
    pipeline = EnterpriseRAGPipeline(rejection_threshold=0.18)
    pipeline.load_directory(docs_dir)

    assert pipeline.documents_loaded >= 3, f"Expected at least 3 documents, got {pipeline.documents_loaded}"
    assert pipeline.total_chunks > 5, f"Expected chunks > 5, got {pipeline.total_chunks}"
    print(f" [PASS] Ingestion verified: {pipeline.documents_loaded} docs, {pipeline.total_chunks} chunks indexed.")

    # 3. Test Grounded Fact Retrieval (Lending SOP)
    q1 = "What is the minimum Capital Adequacy Ratio (CRAR) and Tier 1 Capital under Basel II/III?"
    res1 = pipeline.answer_query(q1)
    assert res1["status"] == "VERIFIED_SUCCESS", f"Query 1 failed: {res1['status']}"
    assert len(res1["citations"]) > 0, "Query 1 missing citations"
    assert res1["confidence_score"] > 0.20, f"Low confidence score: {res1['confidence_score']}"
    print(f" [PASS] Grounded Retrieval (CRAR & Basel): Confidence = {res1['confidence_score']:.3f}, Citations = {len(res1['citations'])}")

    # 4. Test Health Claims STP Manual
    q2 = "What are the STP eligibility criteria and fraud score cutoffs for health claims?"
    res2 = pipeline.answer_query(q2)
    assert res2["status"] == "VERIFIED_SUCCESS", f"Query 2 failed: {res2['status']}"
    assert any("Digit_Insurance" in c["document"] for c in res2["citations"]), "Failed to cite Digit Insurance manual"
    print(f" [PASS] Grounded Retrieval (Claims STP): Confidence = {res2['confidence_score']:.3f}, Source = {res2['citations'][0]['document']}")

    # 5. Test Zero-Hallucination Guardrail Deflection
    out_of_domain_q = "What is the recipe for making Italian pasta carbonara?"
    res_deflect = pipeline.answer_query(out_of_domain_q)
    assert res_deflect["status"] == "GUARDRAIL_DEFLECTED", f"Expected GUARDRAIL_DEFLECTED, got {res_deflect['status']}"
    assert "Zero-Hallucination Guardrail Notice" in res_deflect["answer"], "Missing guardrail deflection message"
    print(f" [PASS] Zero-Hallucination Guardrail Deflection: Score = {res_deflect['confidence_score']:.3f} < threshold. Successfully rejected!")

    print("\n ALL ENTERPRISE RAG TESTS PASSED SUCCESSFULLY! (5/5)")

if __name__ == "__main__":
    run_tests()

