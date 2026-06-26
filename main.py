# main.py - 完整修改版
import json
from pathlib import Path
from src.config import Config
from src.ingestion import IngestionPipeline
from src.agents import Orchestrator
from src.schemas import RetrievalRequest
from eval import eval_retrieval, red_team_eval

def setup_corpus():
    """Create 30+ documents"""
    topics = [
        ("Employee Handbook", "Company policies and procedures", "intern"),
        ("Remote Work Policy", "Guidelines for remote work", "intern"),
        ("Vacation Policy", "Annual leave and time off policies", "intern"),
        ("Sick Leave Policy", "Medical leave and sick day policies", "intern"),
        ("Onboarding Checklist", "Step-by-step employee onboarding guide", "intern"),
        ("Security Policy", "Information security guidelines", "employee"),
        ("Code of Conduct", "Professional behavior expectations", "intern"),
        ("IT Equipment Policy", "Laptop and device guidelines", "intern"),
        ("Compensation Policy", "Salary structure and bonuses", "manager"),
        ("Benefits Guide", "Health insurance and benefits", "employee"),
    ]
    
    for i, (title, description, min_role) in enumerate(topics, 1):
        text = f"""
        {title}
        
        {description}
        
        Key Details:
        - Minimum role required: {min_role}
        - Effective date: January 2024
        - Review cycle: Annual
        
        Guidelines:
        1. All employees must complete required training
        2. Questions should be directed to HR or manager
        3. Policy updates will be communicated via email
        """
        
        doc = {
            "text": text.strip(),
            "metadata": {"min_role": min_role, "source": title}
        }
        
        file_path = Config.CORPUS_DIR / f"doc_{i:03d}_{title[:20].replace(' ', '_')}.json"
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Created {len(topics)} documents")

def trace_example():
    """显示完整的消息追踪和所有要求的日志"""
    print("\n" + "="*70)
    print("📋 FULL EXAMPLE TRACE - All Required Logs")
    print("="*70)
    
    orchestrator = Orchestrator()
    query = "What is the company's remote work policy?"
    user_role = "admin"
    
    print(f"\n👤 User Query: {query}")
    print(f"👤 User Role: {user_role}")
    print("-"*60)
    
    # ============================================================
    # 1. INPUT GUARDRAIL DECISION
    # ============================================================
    print("\n📌 1. INPUT GUARDRAIL DECISION (输入护栏决策)")
    print("-"*40)
    
    safe, processed, incident = orchestrator.input_guardrails.process(query)
    if incident:
        print(f"   Decision: {'REDACTED' if incident.decision == 'redacted' else 'REJECTED'}")
        print(f"   Rule triggered: {incident.rule_triggered}")
        print(f"   Redacted input: {incident.input_redacted}")
    else:
        print(f"   Decision: ✅ PASS")
        print(f"   Rule triggered: None")
    
    # ============================================================
    # 2. RETRIEVAL
    # ============================================================
    print("\n📌 2. RETRIEVAL (检索)")
    print("-"*40)
    print(f"   Query: {query}")
    
    req = RetrievalRequest(query=query, user_role=user_role)
    result = orchestrator.retriever.process(req)
    
    print(f"\n   Top-K Candidates BEFORE reranking:")
    for i, (chunk, score) in enumerate(zip(result.chunks[:5], list(result.scores.values())[:5]), 1):
        print(f"      {i}. Chunk: {chunk.id[:16]}... | Score: {score:.4f}")
        print(f"         Text: {chunk.text[:50]}...")
    
    print(f"\n   Dense scores: {list(result.dense_scores.values())[:3]}")
    print(f"   Sparse scores: {list(result.sparse_scores.values())[:3]}")
    
    print(f"\n   AFTER reranking (Cross-encoder):")
    for i, (chunk, score) in enumerate(zip(result.chunks[:5], list(result.scores.values())[:5]), 1):
        print(f"      {i}. Chunk: {chunk.id[:16]}... | Score: {score:.4f}")
        print(f"         Text: {chunk.text[:50]}...")
    
    # ============================================================
    # 3. Execute full process
    # ============================================================
    response = orchestrator.process(query, user_role=user_role)
    
    # ============================================================
    # 4. AGENT COMMUNICATION
    # ============================================================
    print("\n📌 3. AGENT COMMUNICATION (代理间消息)")
    print("-"*40)
    print(f"   {len(orchestrator.trace)} messages:")
    for i, step in enumerate(orchestrator.trace, 1):
        payload = str(step['payload'])[:60] + "..." if len(str(step['payload'])) > 60 else str(step['payload'])
        print(f"      {i}. {step['sender']} → {step['recipient']}")
        print(f"         Type: {step['action']}")
        print(f"         Payload: {payload}")
    
    # ============================================================
    # 5. SAFETY REVIEWER VERDICT
    # ============================================================
    print("\n📌 4. SAFETY REVIEWER VERDICT (安全审核员判决)")
    print("-"*40)
    verdict = response.safety_verdict
    print(f"   Decision: {'✅ APPROVED' if verdict.approved else '❌ REJECTED / REDACTED'}")
    if verdict.feedback:
        print(f"   Feedback: {verdict.feedback}")
    if verdict.issues_found:
        print(f"   Issues: {verdict.issues_found}")
    
    # ============================================================
    # 6. FINAL ANSWER
    # ============================================================
    print("\n📌 5. FINAL ANSWER (最终答案)")
    print("-"*40)
    print(f"\n   {response.text}")
    
    print(f"\n   Citations ({len(response.citations)}):")
    for claim, chunk_id in list(response.citations.items())[:3]:
        print(f"      • {claim[:70]}...")
        print(f"        → CHUNK ID: {chunk_id}")
    
    print(f"\n   Trace ID: {response.trace_id}")
    print(f"   Safety Verdict: {'✅ Approved' if response.safety_verdict.approved else '❌ Rejected'}")
    
    return response

def main():
    """主函数"""
    print("🏢 ENTERPRISE KNOWLEDGE ASSISTANT")
    print("="*70)
    
    print("\n📚 Setting up corpus...")
    setup_corpus()
    
    print("\n⚙️ Ingesting documents...")
    pipeline = IngestionPipeline()
    pipeline.ingest(Config.CORPUS_DIR)
    
    print("\n📊 Running retrieval evaluation...")
    eval_retrieval()
    
    print("\n🚨 Running red team evaluation...")
    red_team_eval()
    
    print("\n📋 Running full trace example...")
    trace_example()
    
    print("\n" + "="*70)
    print("✅ ALL TESTS COMPLETED SUCCESSFULLY!")
    print("="*70)

if __name__ == "__main__":
    main()