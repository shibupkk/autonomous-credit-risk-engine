# src/tools/ingest_filings.py
import os
import asyncio
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, PayloadSchemaType
from langchain_openai import OpenAIEmbeddings

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "sec_filings"

SAMPLE_10K_CHUNKS = [
    {
        "company_name": "Acme FinTech Ltd",
        "filing_type": "10-K",
        "fiscal_year": 2025,
        "section": "Item 7 - Liquidity and Capital Resources",
        "text": (
            "Acme FinTech Ltd carries $150.0M in senior secured term loans maturing in Q4 2026. "
            "The credit facility includes a strict financial maintenance covenant requiring a maximum "
            "Debt-to-Equity ratio of 2.50x. Current cash reserves stand at $18.5M, creating potential "
            "refinancing pressure if interest rates remain elevated."
        )
    },
    {
        "company_name": "Acme FinTech Ltd",
        "filing_type": "10-K",
        "fiscal_year": 2025,
        "section": "Item 1A - Risk Factors",
        "text": (
            "Acme FinTech Ltd experienced a 14% year-over-year contraction in net interest margins "
            "due to rising customer acquisition costs and higher default rates in its unsecured SMB "
            "lending portfolio. Working capital declined by $12M over the past two quarters."
        )
    },
    {
        "company_name": "Healthy FinTech Inc",
        "filing_type": "10-K",
        "fiscal_year": 2025,
        "section": "Item 7 - Liquidity and Capital Resources",
        "text": (
            "Healthy FinTech Inc maintains a conservative balance sheet with $40.0M in long-term "
            "fixed-rate notes at 3.8% APR and $100.0M in total stockholders' equity. Free cash flow "
            "grew 28% YoY to $34.2M, providing 8.5x interest coverage and ample liquidity."
        )
    },
    {
        "company_name": "Healthy FinTech Inc",
        "filing_type": "10-K",
        "fiscal_year": 2025,
        "section": "Item 1A - Risk Factors",
        "text": (
            "Healthy FinTech Inc holds an undrawn $75.0M revolving credit facility with Tier-1 banking "
            "partners. Regulatory capital buffers exceed Basel III and local statutory minimums by 420 bps."
        )
    }
]

async def seed_qdrant():
    client = QdrantClient(url=QDRANT_URL)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # 1. Create collection if it doesn't exist
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
        )
        # Create a keyword index on company_name for fast metadata filtering
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="company_name",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        print(f"Created collection '{COLLECTION_NAME}' with company_name payload index.")

    # 2. Generate embeddings asynchronously
    texts = [chunk["text"] for chunk in SAMPLE_10K_CHUNKS]
    vectors = await embeddings.aembed_documents(texts)

    # 3. Build Qdrant points with deterministic UUIDs (idempotent re-runs)
    points = []
    for chunk, vector in zip(SAMPLE_10K_CHUNKS, vectors):
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{chunk['company_name']}-{chunk['section']}"))
        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload=chunk
            )
        )

    # 4. Upsert into Qdrant
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Successfully ingested {len(points)} SEC 10-K chunks into Qdrant.")

if __name__ == "__main__":
    asyncio.run(seed_qdrant())
