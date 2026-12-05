# src/agents/rag_agent.py
import os
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from langchain_openai import OpenAIEmbeddings
from src.schemas.portfolio import RiskState

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
qdrant = QdrantClient(url=QDRANT_URL)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

async def corporate_rag_node(state: RiskState) -> dict:
    """Retrieves company-specific SEC filing chunks and debt covenants from Qdrant."""
    query = f"Financial risk factors, liquidity, and debt obligations for {state.company_name}"
    query_vector = await embeddings.aembed_query(query)

    company_filter = Filter(
        must=[
            FieldCondition(
                key="company_name",
                match=MatchValue(value=state.company_name)
            )
        ]
    )

    try:
        response = qdrant.query_points(
            collection_name="sec_filings",
            query=query_vector,
            query_filter=company_filter,
            limit=3
        )
        retrieved_docs = [
            f"[{hit.payload.get('section', 'SEC Filing')}]: {hit.payload.get('text', '')}"
            for hit in response.points
        ]
        if not retrieved_docs:
            retrieved_docs = [f"No SEC filings found in Qdrant for {state.company_name}."]
    except Exception as e:
        retrieved_docs = [f"Fallback Context (Qdrant unavailable: {str(e)})"]

    return {
        "rag_context": retrieved_docs,
        "audit_log": state.audit_log + [f"RAG Agent: Retrieved {len(retrieved_docs)} SEC filing chunks for {state.company_name}."]
    }
