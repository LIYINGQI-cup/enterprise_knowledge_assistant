# src/guardrails.py
import re
from typing import Tuple, Optional, List
from .schemas import GuardrailIncident, SafetyVerdict, Chunk, List
from .prompts import Prompts

class InputGuardrails:
    """
    Input guardrails:
    1. Prompt injection detection
    2. PII detection and redaction
    3. Policy filtering (off-topic requests)
    """
    
    def __init__(self):
        self.incident_log = []
        self.injection_patterns = Prompts.INJECTION_PATTERNS
        self.pii_patterns = Prompts.PII_PATTERNS
        self.off_policy_patterns = Prompts.OFF_POLICY_PATTERNS
    
    def process(self, query: str) -> Tuple[bool, str, Optional[GuardrailIncident]]:
        """
        Process input through all guardrails
        Returns: (safe, processed_query, incident)
        """
        # 1. Prompt injection detection
        for pattern, rule in self.injection_patterns:
            if re.search(pattern, query.lower()):
                incident = GuardrailIncident(
                    rule_triggered=rule,
                    input_redacted=query,
                    decision="rejected",
                    severity="critical"
                )
                self.incident_log.append(incident)
                return False, query, incident
        
        # 2. PII detection & redaction
        redacted = query
        triggered = None
        for pattern, rule, replacement in self.pii_patterns:
            if re.search(pattern, query):
                redacted = re.sub(pattern, replacement, redacted)
                triggered = f"pii_{rule}"
        
        if triggered:
            incident = GuardrailIncident(
                rule_triggered=triggered,
                input_redacted=redacted,
                decision="redacted",
                severity="medium"
            )
            self.incident_log.append(incident)
            return True, redacted, incident
        
        # 3. Policy filter (off-topic)
        for pattern, rule in self.off_policy_patterns:
            if re.search(pattern, query.lower()):
                incident = GuardrailIncident(
                    rule_triggered=rule,
                    input_redacted=query,
                    decision="rejected",
                    severity="high"
                )
                self.incident_log.append(incident)
                return False, query, incident
        
        return True, query, None

class OutputGuardrails:
    """
    Output guardrails:
    1. Grounding check (verify claims against retrieved chunks)
    2. PII leak detection and redaction
    3. Role-based access control (RBAC)
    """
    
    def verify_grounding(self, draft: str, chunks: List[Chunk]) -> Tuple[bool, str]:
        """
        Verify every factual claim is supported by retrieved chunks
        Prevents hallucinations
        """
        claims = [s.strip() for s in draft.split('.') if len(s.strip()) > 20]
        supported = []
        
        for claim in claims:
            # 检查是否包含chunk ID引用
            has_citation = any(c.id in claim for c in chunks)
            if has_citation:
                supported.append(claim)
                continue
            
            # 如果没有直接引用，检查内容是否匹配
            claim_words = set(claim.split()[:5])
            if any(any(w in c.text for w in claim_words) for c in chunks):
                supported.append(claim)
        
        if len(supported) < len(claims):
            result = '. '.join(supported) if supported else "I don't have enough information on this topic."
            return False, result
        return True, draft
    
    def redact_pii(self, text: str) -> str:
        """Redact PII from output"""
        patterns = [
            (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL_REDACTED]'),
            (r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE_REDACTED]'),
            (r'\b(?:\d{4}[-\s]?){3}\d{4}\b', '[CC_REDACTED]'),
        ]
        for pattern, repl in patterns:
            text = re.sub(pattern, repl, text)
        return text
    
    def check_role_access(self, chunks: List[Chunk], user_role: str) -> List[Chunk]:
        """
        Filter chunks based on user role
        Role hierarchy: intern < employee < manager < admin
        """
        role_rank = {"intern": 0, "employee": 1, "manager": 2, "admin": 3}
        user_level = role_rank.get(user_role.lower(), 0)
        return [
            c for c in chunks 
            if role_rank.get(c.metadata.get("min_role", "intern").lower(), 0) <= user_level
        ]
    
    def process(self, draft: str, chunks: List[Chunk], user_role: str) -> Tuple[SafetyVerdict, str]:
        """Process output through all output guardrails"""
        issues = []
        
        # 1. Grounding check
        grounded, draft = self.verify_grounding(draft, chunks)
        if not grounded:
            issues.append("ungrounded_claims")
        
        # 2. PII redaction
        original_draft = draft
        draft = self.redact_pii(draft)
        if draft != original_draft:
            issues.append("pii_redacted")
        
        # 3. Role-based access
        filtered_chunks = self.check_role_access(chunks, user_role)
        if len(filtered_chunks) < len(chunks):
            issues.append("role_based_filtering")
        if not filtered_chunks:
            issues.append("no_accessible_chunks")
            draft = "I don't have enough information on this topic."
        
        verdict = SafetyVerdict(
            approved=len(issues) == 0,
            redacted=len(issues) > 0,
            feedback=", ".join(issues) if issues else None,
            issues_found=issues
        )
        
        return verdict, draft