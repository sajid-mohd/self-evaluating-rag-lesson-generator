"""
Explicit definitions for failure states in the system.
"""
from enum import Enum

class FailureTaxonomy(str, Enum):
    # Content quality issues (triggers targeted regeneration)
    CONTENT_FAILURE = "content_failure"
    
    # RAG Retrieval failures (e.g. no FAISS results, no reference chunks)
    RETRIEVAL_FAILURE = "retrieval_failure"
    
    # LLM Generator failures (e.g. timeout, empty response, API error)
    GENERATION_FAILURE = "generation_failure"
    
    # LLM Evaluator failures (e.g. malformed JSON, schema validation failure, empty response)
    EVALUATOR_FAILURE = "evaluator_failure"
    
    # Experience memory failures (e.g. corrupt JSON)
    MEMORY_FAILURE = "memory_failure"
    
    # System logic/limits (e.g. max retries reached, impossible states)
    WORKFLOW_FAILURE = "workflow_failure"
    
    # Deep system errors (e.g. missing API key, missing dependencies)
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"
