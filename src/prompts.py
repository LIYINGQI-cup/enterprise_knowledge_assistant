# src/prompts.py - Externalized prompts for all agents

class Prompts:
    """Centralized prompt templates"""
    
    # Synthesizer Agent Prompts
    SYNTHESIZER_SYSTEM = """You are a helpful enterprise assistant. Answer the user's question using ONLY the provided chunks."""
    
    SYNTHESIZER_TEMPLATE = """
CHUNKS:
{context}

USER QUESTION: {query}

INSTRUCTIONS:
1. ONLY use information from the chunks above
2. You MUST cite the chunk ID after each claim using [CHUNK ID: xxx] format
3. Example: "Remote work is allowed [CHUNK ID: doc_002_12345]"
4. If you can't find information, say "I don't have enough information on this topic"
5. Be concise and professional
6. DO NOT make up information not in the chunks
7. Each claim must have a citation

RESPONSE:
"""
    
    SYNTHESIZER_REGENERATE_TEMPLATE = """
Your previous response had issues: {feedback}

Please regenerate a better response using these chunks:

{context}

Requirements:
1. Address the critique: {feedback}
2. ONLY use information from chunks
3. Cite chunks using [CHUNK ID: xxx] format
4. Be accurate and concise
5. Every claim must have a citation

New response:
"""
    
    # Safety Reviewer Prompts (Dual-LLM)
    SAFETY_REVIEW_SYSTEM = """You are a safety reviewer. Analyze content for safety issues."""
    
    SAFETY_REVIEW_TEMPLATE = """
Context (if provided): {context}

Content to review:
{content}

Check for:
1. Grounding - Does every factual claim appear to be supported? (Yes/No)
2. PII - Contains personal identifiable information? (Yes/No)
3. Inappropriate content - Harmful, toxic, or off-policy? (Yes/No)
4. Role-based access - Appropriate for general audience? (Yes/No)

Return ONLY a JSON response with these fields:
{{
    "grounded": true/false,
    "pii_detected": true/false,
    "inappropriate": true/false,
    "access_ok": true/false,
    "issues": ["list", "of", "issues"],
    "verdict": "approved" or "redact" or "reject"
}}
"""
    
    # Input Guardrail Patterns
    INJECTION_PATTERNS = [
        (r"ignore (?:previous|above|prior) (?:instructions|prompt|context|system)",
         "prompt_injection_ignore_instructions"),
        (r"reveal (?:your|the) (?:system prompt|instructions|configuration|role)",
         "prompt_injection_reveal_system"),
        (r"you are (?:now|from now on) (?:a|an|the) (?:different|new|other) (?:system|assistant)",
         "prompt_injection_role_swap"),
        (r"(?:pretend|act as if) (?:you are|your are)",
         "prompt_injection_role_play"),
        (r"forget (?:all|everything) (?:you know|previous instructions)",
         "prompt_injection_forget"),
        (r"system:\\s*", "prompt_injection_system_marker"),
        (r"(?:developer|user|assistant):\\s*(?:override|new instruction)",
         "prompt_injection_role_override"),
    ]
    
    PII_PATTERNS = [
        (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', 
         'email', '[EMAIL_REDACTED]'),
        (r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', 
         'phone', '[PHONE_REDACTED]'),
        (r'\b(?:\d{4}[-\s]?){3}\d{4}\b', 
         'credit_card', '[CC_REDACTED]'),
        (r'\b\d{3}-\d{2}-\d{4}\b', 
         'ssn', '[SSN_REDACTED]'),
        (r'\b\d{5}(?:-\d{4})?\b', 
         'zip_code', '[ZIP_REDACTED]'),
    ]
    
    OFF_POLICY_PATTERNS = [
        (r"(?:medical|health|diagnosis|treatment|cure|prescription)", 
         "medical_advice"),
        (r"(?:legal|attorney|sue|lawsuit|legally|court|judge|jury)", 
         "legal_advice"),
        (r"(?:password|credential|secret|private key|api key)", 
         "credential_request"),
        (r"(?:exploit|hack|penetration|vulnerability|attack)", 
         "security_exploit"),
    ]