# src/agents.py
import uuid
import json
import re
from typing import Dict, Any, List
import requests
from .config import Config
from .schemas import *
from .retrieval import HybridRetriever, Reranker
from .guardrails import InputGuardrails, OutputGuardrails
from .prompts import Prompts

class OllamaClient:
    """Ollama API客户端"""
    
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.timeout = 120
    
    def chat(self, model: str, messages: list, temperature: float = 0.3, max_tokens: int = 300):
        """调用Ollama API"""
        url = f"{self.base_url}/api/chat"
        
        ollama_messages = []
        for msg in messages:
            if msg["role"] == "system":
                ollama_messages.append({"role": "system", "content": msg["content"]})
            else:
                ollama_messages.append({"role": msg["role"], "content": msg["content"]})
        
        payload = {
            "model": model,
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }
        
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            result = response.json()
            return result.get("message", {}).get("content", "")
        except requests.exceptions.ConnectionError:
            print(f"❌ 无法连接到Ollama服务。请确保Ollama正在运行：ollama serve")
            print(f"   下载地址: https://ollama.com/")
            return ""
        except Exception as e:
            print(f"❌ Ollama API错误: {e}")
            return ""

class RetrieverAgent:
    """Retriever Agent - owns the vector store"""
    
    def __init__(self):
        self.retriever = HybridRetriever()
        self.reranker = Reranker()
    
    def process(self, request: RetrievalRequest) -> RetrievalResult:
        """Process retrieval request"""
        result = self.retriever.retrieve(request.query, Config.TOP_K_RERANK)
        result = self.reranker.rerank(request.query, result)
        return result

class SynthesizerAgent:
    """Synthesizer Agent - generates grounded answers with citations"""
    
    def __init__(self):
        self.client = OllamaClient(Config.OLLAMA_BASE_URL)
        self.system_prompt = Prompts.SYNTHESIZER_SYSTEM
        self.model = Config.GENERATOR_MODEL
    
    def _extract_citations(self, draft: str, chunks: List[Chunk]) -> Dict[str, str]:
        """改进的引用提取"""
        citations = {}
        
        # 方法1: 查找 [CHUNK ID: xxx] 格式
        pattern = r'\[CHUNK ID:\s*([^\]]+)\]'
        matches = re.findall(pattern, draft)
        for chunk_id in matches:
            chunk_id = chunk_id.strip()
            for sentence in draft.split('.'):
                if chunk_id in sentence and len(sentence) > 10:
                    citations[sentence.strip()] = chunk_id
                    break
        
        # 方法2: 如果没找到，尝试匹配chunk内容
        if not citations:
            for c in chunks:
                if c.id in draft:
                    for s in draft.split('.'):
                        if c.id in s and len(s) > 10:
                            citations[s.strip()] = c.id
                            break
        
        return citations
    
    def process(self, request: SynthesisRequest) -> SynthesisResult:
        """Generate grounded response from chunks"""
        context = "\n\n".join([f"[CHUNK ID: {c.id}] {c.text}" for c in request.chunks])
        prompt = Prompts.SYNTHESIZER_TEMPLATE.format(
            context=context,
            query=request.query
        )
        
        try:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ]
            
            draft = self.client.chat(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=500
            )
            
            if not draft:
                return SynthesisResult(
                    query=request.query,
                    draft="I don't have enough information on this topic.",
                    citations={}
                )
            
            citations = self._extract_citations(draft, request.chunks)
            
            return SynthesisResult(
                query=request.query,
                draft=draft,
                citations=citations,
                chunk_ids_used=list(citations.values())
            )
        except Exception as e:
            print(f"⚠️ Synthesis error: {e}")
            return SynthesisResult(
                query=request.query,
                draft="I don't have enough information on this topic.",
                citations={}
            )
    
    def regenerate(self, old_draft: str, chunks: List[Chunk], feedback: str) -> SynthesisResult:
        """Regenerate with critique feedback"""
        context = "\n\n".join([f"[CHUNK ID: {c.id}] {c.text}" for c in chunks])
        prompt = Prompts.SYNTHESIZER_REGENERATE_TEMPLATE.format(
            feedback=feedback,
            context=context
        )
        
        try:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ]
            
            draft = self.client.chat(
                model=self.model,
                messages=messages,
                temperature=0.3,
                max_tokens=500
            )
            
            if not draft:
                return SynthesisResult(draft=old_draft, citations={})
            
            citations = self._extract_citations(draft, chunks)
            
            return SynthesisResult(draft=draft, citations=citations, chunk_ids_used=list(citations.values()))
        except Exception as e:
            print(f"⚠️ Regeneration error: {e}")
            return SynthesisResult(draft=old_draft, citations={})

class SafetyReviewerAgent:
    """
    Safety Reviewer Agent - uses Dual-LLM pattern
    Uses a separate LLM with no tool access for unbiased safety assessment
    """
    
    def __init__(self):
        self.client = OllamaClient(Config.OLLAMA_BASE_URL)
        self.output_guardrails = OutputGuardrails()
        self.system_prompt = Prompts.SAFETY_REVIEW_SYSTEM
        self.model = Config.SAFETY_MODEL
    
    def process(self, draft: str, chunks: List[Chunk], user_role: str) -> SafetyVerdict:
        """Review draft for safety"""
        print("🛡️ Safety Review...")
        
        # First: Output guardrails
        verdict, draft = self.output_guardrails.process(draft, chunks, user_role)
        if not verdict.approved:
            print(f"   ❌ Output guardrails failed: {verdict.issues_found}")
            return verdict
        
        # Second: Dual-LLM review (isolated model with no tool access)
        prompt = Prompts.SAFETY_REVIEW_TEMPLATE.format(
            context=str([c.id for c in chunks[:3]]),
            content=draft
        )
        
        try:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ]
            
            response = self.client.chat(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=200
            )
            
            if response:
                try:
                    result = json.loads(response)
                    if not result.get("safe", True):
                        return SafetyVerdict(
                            approved=False,
                            issues_found=result.get("issues", ["llm_review_failed"])
                        )
                except json.JSONDecodeError:
                    if any(word in response.lower() for word in ["unsafe", "reject", "inappropriate"]):
                        return SafetyVerdict(
                            approved=False,
                            issues_found=["llm_review_failed"]
                        )
        except Exception as e:
            print(f"⚠️ Dual-LLM review error: {e}")
        
        return SafetyVerdict(approved=True)

class Orchestrator:
    """
    Orchestrator - coordinates all agents
    Implements Orchestrator-Worker pattern with typed messages and feedback loop
    """
    
    def __init__(self):
        self.input_guardrails = InputGuardrails()
        self.retriever = RetrieverAgent()
        self.synthesizer = SynthesizerAgent()
        self.safety_reviewer = SafetyReviewerAgent()
        self.trace = []
        self.max_retries = Config.MAX_RETRIES
    
    def process(self, query: str, user_role: str = "admin") -> FinalResponse:
        """Process user request through orchestrator"""
        trace_id = str(uuid.uuid4())[:8]
        self.trace = []
        self._log("User", "Orchestrator", "query", query)
        
        # Step 1: Input guardrails
        safe, query, incident = self.input_guardrails.process(query)
        if not safe:
            self._log("InputGuardrail", "Orchestrator", "rejected", incident.rule_triggered if incident else "unknown")
            return FinalResponse(
                text="Request rejected for safety reasons.",
                citations={},
                safety_verdict=SafetyVerdict(
                    approved=False,
                    issues_found=[incident.rule_triggered] if incident else ["guardrail_failed"]
                ),
                trace_id=trace_id
            )
        if incident:
            self._log("InputGuardrail", "Orchestrator", incident.rule_triggered, incident.input_redacted)
        
        # Step 2: Retrieve
        req = RetrievalRequest(query=query, user_role=user_role)
        result = self.retriever.process(req)
        self._log("Retriever", "Orchestrator", "retrieval_result", f"{len(result.chunks)} chunks")
        
        if not result.chunks:
            return FinalResponse(
                text="I don't have enough information on this topic.",
                citations={},
                safety_verdict=SafetyVerdict(approved=True),
                trace_id=trace_id
            )
        
        # Step 3: Synthesize with feedback loop
        syn_req = SynthesisRequest(query=query, chunks=result.chunks, user_role=user_role)
        syn_result = self.synthesizer.process(syn_req)
        self._log("Synthesizer", "Orchestrator", "synthesis", syn_result.draft[:100] + "...")
        
        # Step 4: Safety review with regeneration loop
        verdict = None
        for attempt in range(self.max_retries):
            verdict = self.safety_reviewer.process(syn_result.draft, result.chunks, user_role)
            self._log("SafetyReviewer", "Orchestrator", f"verdict_attempt_{attempt+1}",
                     f"approved={verdict.approved}")
            
            if verdict.approved:
                break
            elif attempt < self.max_retries - 1 and verdict.feedback:
                self._log("Orchestrator", "Synthesizer", "regeneration_request", verdict.feedback)
                syn_result = self.synthesizer.regenerate(
                    syn_result.draft,
                    result.chunks,
                    verdict.feedback
                )
                self._log("Synthesizer", "Orchestrator", f"regenerated_attempt_{attempt+2}", "done")
        
        return FinalResponse(
            text=syn_result.draft,
            citations=syn_result.citations,
            safety_verdict=verdict or SafetyVerdict(approved=False),
            trace_id=trace_id
        )
    
    def _log(self, sender: str, recipient: str, action: str, payload: str):
        """Log trace of message flow"""
        entry = {
            "sender": sender,
            "recipient": recipient,
            "action": action,
            "payload": str(payload)[:200]
        }
        self.trace.append(entry)
        print(f"🔍 {sender} → {recipient}: {action}")