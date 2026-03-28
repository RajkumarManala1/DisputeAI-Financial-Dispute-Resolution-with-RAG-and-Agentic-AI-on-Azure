"""
DisputeAI — RAG Engine + Agentic Workflow
==========================================
This module provides:
1. RAG query function (retrieve + generate grounded answers)
2. Agentic workflow (classify → retrieve → validate → respond/escalate)
"""

import os
import json
from dotenv import load_dotenv
from openai import AzureOpenAI
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from azure.core.credentials import AzureKeyCredential

load_dotenv()

# Configuration
OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "embedding-small")
CHAT_DEPLOYMENT = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")
API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
SEARCH_API_KEY = os.getenv("AZURE_SEARCH_API_KEY")
INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX_NAME", "dispute-knowledge-base")

# Clients
openai_client = AzureOpenAI(
    azure_endpoint=OPENAI_ENDPOINT,
    api_key=OPENAI_API_KEY,
    api_version=API_VERSION
)

search_client = SearchClient(
    endpoint=SEARCH_ENDPOINT,
    index_name=INDEX_NAME,
    credential=AzureKeyCredential(SEARCH_API_KEY)
)


# ─────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────

def get_embedding(text):
    """Generate embedding for a query."""
    response = openai_client.embeddings.create(
        input=text,
        model=EMBEDDING_DEPLOYMENT
    )
    return response.data[0].embedding


def search_knowledge_base(query, top_k=5):
    """Search the knowledge base using hybrid (text + vector) search."""
    query_embedding = get_embedding(query)

    results = search_client.search(
        search_text=query,
        vector_queries=[
            VectorizedQuery(
                vector=query_embedding,
                k_nearest_neighbors=top_k,
                fields="embedding"
            )
        ],
        select=["id", "title", "filename", "chunk_index", "content"],
        top=top_k
    )

    chunks = []
    for result in results:
        chunks.append({
            "id": result["id"],
            "title": result["title"],
            "filename": result["filename"],
            "chunk_index": result["chunk_index"],
            "content": result["content"],
            "score": result["@search.score"]
        })

    return chunks


def call_gpt(system_prompt, user_prompt, temperature=0.1, json_mode=False):
    """Call Azure OpenAI GPT-4o."""
    kwargs = {
        "model": CHAT_DEPLOYMENT,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": temperature,
        "max_tokens": 2000,
    }

    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    response = openai_client.chat.completions.create(**kwargs)
    return response.choices[0].message.content


# ─────────────────────────────────────────────
# Component 1: Simple RAG Query
# ─────────────────────────────────────────────

def rag_query(user_question, top_k=5):
    """
    Simple RAG: Retrieve relevant chunks and generate a grounded answer.
    Returns the answer and the source chunks used.
    """

    # Retrieve
    chunks = search_knowledge_base(user_question, top_k=top_k)

    # Build context from retrieved chunks
    context = ""
    for i, chunk in enumerate(chunks):
        context += f"\n--- Source {i+1}: {chunk['title']} (chunk {chunk['chunk_index']}) ---\n"
        context += chunk["content"]
        context += "\n"

    # Generate
    system_prompt = """You are a financial dispute resolution expert at Acme Financial Services. 
Your job is to answer questions using ONLY the provided policy documents. 

Rules:
- Answer based ONLY on the provided context. Never make up information.
- Cite the specific document and section when referencing a policy.
- If the context doesn't contain enough information to answer, say so clearly.
- Use a professional but helpful tone, as if advising a dispute analyst.
- Be specific with timelines, procedures, and regulatory requirements.
- When referencing regulations, specify Regulation E or Regulation Z as applicable."""

    user_prompt = f"""Question: {user_question}

Context from knowledge base:
{context}

Provide a detailed, grounded answer with specific citations to the source documents."""

    answer = call_gpt(system_prompt, user_prompt)

    return {
        "question": user_question,
        "answer": answer,
        "sources": chunks
    }


# ─────────────────────────────────────────────
# Component 2: Agentic Workflow
# ─────────────────────────────────────────────

def agent_classify(dispute_description):
    """
    Agent Step 1: Classify the dispute type and extract key details.
    """
    system_prompt = """You are a dispute classification agent. Analyze the dispute description and classify it.

Return a JSON object with these fields:
{
    "dispute_category": "UNAUTH | BILLING | FRAUD | MERCHANT",
    "dispute_subcategory": "specific subcategory code (e.g., BILLING-DUPLICATE, UNAUTH-CNP, FRAUD-PHISHING)",
    "applicable_regulation": "Regulation E | Regulation Z | Card Network Rules | Multiple",
    "key_details": {
        "transaction_type": "debit | credit | ACH | other",
        "estimated_amount": "amount if mentioned, else unknown",
        "merchant_name": "merchant if mentioned, else unknown",
        "urgency": "high | medium | low"
    },
    "classification_confidence": 0.0 to 1.0,
    "reasoning": "brief explanation of why this classification was chosen"
}

ONLY return valid JSON. No other text."""

    user_prompt = f"Dispute description: {dispute_description}"

    result = call_gpt(system_prompt, user_prompt, json_mode=True)

    try:
        return json.loads(result)
    except json.JSONDecodeError:
        return {
            "dispute_category": "UNKNOWN",
            "dispute_subcategory": "UNKNOWN",
            "applicable_regulation": "Unknown",
            "key_details": {},
            "classification_confidence": 0.0,
            "reasoning": "Failed to parse classification"
        }


def agent_retrieve(dispute_description, classification):
    """
    Agent Step 2: Retrieve relevant policy sections based on classification.
    Uses the classification to build targeted search queries.
    """
    category = classification.get("dispute_category", "")
    subcategory = classification.get("dispute_subcategory", "")
    regulation = classification.get("applicable_regulation", "")

    # Build targeted queries based on classification
    queries = [
        dispute_description,
        f"{category} {subcategory} dispute procedure",
        f"{regulation} compliance requirements {category}",
    ]

    all_chunks = []
    seen_ids = set()

    for query in queries:
        chunks = search_knowledge_base(query, top_k=3)
        for chunk in chunks:
            if chunk["id"] not in seen_ids:
                seen_ids.add(chunk["id"])
                all_chunks.append(chunk)

    # Sort by relevance score and return top results
    all_chunks.sort(key=lambda x: x["score"], reverse=True)
    return all_chunks[:7]


def agent_validate(answer, sources, classification):
    """
    Agent Step 3: Validate the response for compliance and accuracy.
    """
    system_prompt = """You are a compliance validation agent. Review the proposed dispute response and validate it.

Check for:
1. REGULATORY COMPLIANCE: Does the response correctly reference applicable regulations (Reg E, Reg Z)?
2. TIMELINE ACCURACY: Are the stated timelines correct per regulation?
3. PII SAFETY: Does the response contain any personally identifiable information that shouldn't be there?
4. COMPLETENESS: Does the response address the customer's concern fully?
5. ESCALATION CHECK: Should this case be escalated based on amount, complexity, or risk?

Return a JSON object:
{
    "validation_passed": true | false,
    "compliance_check": "PASS | FAIL | WARNING",
    "compliance_notes": "specific compliance observations",
    "pii_detected": false,
    "pii_details": "none or description of PII found",
    "completeness_score": 0.0 to 1.0,
    "escalation_recommended": false,
    "escalation_reason": "none or reason for escalation",
    "confidence_score": 0.0 to 1.0,
    "suggestions": ["list of improvement suggestions if any"]
}

ONLY return valid JSON."""

    source_titles = [s["title"] for s in sources]
    category = classification.get("dispute_category", "")
    subcategory = classification.get("dispute_subcategory", "")

    user_prompt = f"""Dispute Category: {category} - {subcategory}
Applicable Regulation: {classification.get('applicable_regulation', 'Unknown')}
Sources Used: {', '.join(source_titles)}

Proposed Response:
{answer}

Validate this response for compliance, accuracy, and completeness."""

    result = call_gpt(system_prompt, user_prompt, json_mode=True)

    try:
        return json.loads(result)
    except json.JSONDecodeError:
        return {
            "validation_passed": False,
            "compliance_check": "ERROR",
            "compliance_notes": "Validation failed to parse",
            "pii_detected": False,
            "completeness_score": 0.0,
            "escalation_recommended": True,
            "escalation_reason": "Validation error — manual review required",
            "confidence_score": 0.0,
            "suggestions": ["Manual review required due to validation error"]
        }


def agent_respond(dispute_description, classification, sources, validation):
    """
    Agent Step 4: Generate final response or escalate.
    """
    # Check if escalation is needed
    escalation_needed = False
    escalation_reasons = []

    # Check validation results
    if validation.get("escalation_recommended", False):
        escalation_needed = True
        escalation_reasons.append(validation.get("escalation_reason", "Validation flagged for escalation"))

    if validation.get("compliance_check") == "FAIL":
        escalation_needed = True
        escalation_reasons.append("Compliance check failed")

    if validation.get("confidence_score", 0) < 0.7:
        escalation_needed = True
        escalation_reasons.append(f"Low confidence score: {validation.get('confidence_score', 0)}")

    if classification.get("classification_confidence", 0) < 0.7:
        escalation_needed = True
        escalation_reasons.append(f"Low classification confidence: {classification.get('classification_confidence', 0)}")

    # Check for high-value disputes
    amount = classification.get("key_details", {}).get("estimated_amount", "unknown")
    if amount != "unknown":
        try:
            amount_val = float(str(amount).replace("$", "").replace(",", ""))
            if amount_val > 5000:
                escalation_needed = True
                escalation_reasons.append(f"High-value dispute: ${amount_val:,.2f}")
        except ValueError:
            pass

    if escalation_needed:
        return {
            "action": "ESCALATE",
            "escalation_reasons": escalation_reasons,
            "escalation_tier": "Tier 2 — Senior Dispute Analyst",
            "response": None
        }

    # Generate final response
    context = ""
    for i, chunk in enumerate(sources):
        context += f"\n--- {chunk['title']} ---\n{chunk['content']}\n"

    system_prompt = """You are a senior dispute resolution specialist at Acme Financial Services.
Generate a clear, professional response for the dispute analyst handling this case.

Your response must:
1. State the dispute classification and applicable regulation
2. Outline the specific steps to resolve per company policy
3. Include relevant timelines (investigation deadlines, provisional credit, etc.)
4. Reference specific policy documents and sections
5. Note any special considerations or risk factors
6. Recommend next actions for the analyst

Format the response with clear sections. Be specific and actionable."""

    user_prompt = f"""Dispute: {dispute_description}

Classification: {classification.get('dispute_category')} — {classification.get('dispute_subcategory')}
Regulation: {classification.get('applicable_regulation')}

Relevant Policy Context:
{context}

Generate the resolution guidance for the analyst."""

    answer = call_gpt(system_prompt, user_prompt)

    return {
        "action": "RESPOND",
        "escalation_reasons": [],
        "escalation_tier": None,
        "response": answer
    }


def run_agentic_workflow(dispute_description):
    """
    Execute the full agentic workflow:
    Step 1: Classify → Step 2: Retrieve → Step 3: Validate → Step 4: Respond/Escalate
    
    Returns a complete audit trail of all steps.
    """
    audit_trail = {
        "input": dispute_description,
        "steps": []
    }

    # Step 1: Classify
    print("  [Agent] Step 1: Classifying dispute...")
    classification = agent_classify(dispute_description)
    audit_trail["steps"].append({
        "step": 1,
        "name": "Classify",
        "result": classification
    })

    # Step 2: Retrieve
    print("  [Agent] Step 2: Retrieving relevant policies...")
    sources = agent_retrieve(dispute_description, classification)
    audit_trail["steps"].append({
        "step": 2,
        "name": "Retrieve",
        "result": {
            "chunks_retrieved": len(sources),
            "sources": [{"title": s["title"], "chunk": s["chunk_index"], "score": round(s["score"], 4)} for s in sources]
        }
    })

    # Step 3: Generate initial answer for validation
    print("  [Agent] Step 3: Generating and validating response...")
    context = "\n".join([f"--- {s['title']} ---\n{s['content']}" for s in sources])

    initial_answer = call_gpt(
        "You are a dispute resolution expert. Answer based ONLY on the provided context.",
        f"Dispute: {dispute_description}\n\nContext:\n{context}\n\nProvide resolution guidance."
    )

    validation = agent_validate(initial_answer, sources, classification)
    audit_trail["steps"].append({
        "step": 3,
        "name": "Validate",
        "result": validation
    })

    # Step 4: Respond or Escalate
    print("  [Agent] Step 4: Generating final response...")
    final = agent_respond(dispute_description, classification, sources, validation)
    audit_trail["steps"].append({
        "step": 4,
        "name": "Respond" if final["action"] == "RESPOND" else "Escalate",
        "result": {
            "action": final["action"],
            "escalation_reasons": final["escalation_reasons"],
            "escalation_tier": final["escalation_tier"]
        }
    })

    # Build final output
    audit_trail["final_response"] = final.get("response")
    audit_trail["action"] = final["action"]
    audit_trail["classification"] = classification
    audit_trail["sources"] = [{"title": s["title"], "filename": s["filename"], "chunk": s["chunk_index"]} for s in sources]
    audit_trail["validation"] = validation

    return audit_trail


# ─────────────────────────────────────────────
# Quick Test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("DisputeAI — RAG Engine Test")
    print("=" * 60)

    # Test 1: Simple RAG
    print("\n--- Test 1: Simple RAG Query ---")
    result = rag_query("A customer says they were charged twice for the same Amazon purchase of $85.99")
    print(f"\nAnswer:\n{result['answer']}")
    print(f"\nSources used: {len(result['sources'])}")
    for s in result['sources']:
        print(f"  - {s['title']} (chunk {s['chunk_index']}, score: {s['score']:.4f})")

    # Test 2: Agentic Workflow
    print("\n\n--- Test 2: Agentic Workflow ---")
    audit = run_agentic_workflow(
        "Customer reports their debit card was stolen yesterday. They see 3 unauthorized "
        "transactions totaling $2,300 at electronics stores they've never visited. "
        "Card has been blocked. Customer wants a refund."
    )

    print(f"\nAction: {audit['action']}")
    print(f"Category: {audit['classification']['dispute_category']} — {audit['classification']['dispute_subcategory']}")
    print(f"Confidence: {audit['classification']['classification_confidence']}")
    print(f"Compliance: {audit['validation']['compliance_check']}")

    if audit['action'] == "RESPOND":
        print(f"\nFinal Response:\n{audit['final_response']}")
    else:
        print(f"\nEscalated to: {audit['steps'][-1]['result']['escalation_tier']}")
        print(f"Reasons: {audit['steps'][-1]['result']['escalation_reasons']}")

    print("\n" + "=" * 60)
    print("Tests complete!")
    print("=" * 60)
