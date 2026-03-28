import os
from dotenv import load_dotenv
from openai import AzureOpenAI
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from azure.core.credentials import AzureKeyCredential

load_dotenv()
OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "embedding-small")
API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
SEARCH_API_KEY = os.getenv("AZURE_SEARCH_API_KEY")
INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX_NAME", "dispute-knowledge-base")

def get_embedding(text):
    client = AzureOpenAI(azure_endpoint=OPENAI_ENDPOINT, api_key=OPENAI_API_KEY, api_version=API_VERSION)
    response = client.embeddings.create(input=text, model=EMBEDDING_DEPLOYMENT)
    return response.data[0].embedding

def test_vector_search(query, top_k=3):
    print(f"\n{'='*60}")
    print(f"Query: \"{query}\"")
    print(f"{'='*60}")
    query_embedding = get_embedding(query)
    search_client = SearchClient(endpoint=SEARCH_ENDPOINT, index_name=INDEX_NAME, credential=AzureKeyCredential(SEARCH_API_KEY))
    results = search_client.search(
        search_text=query,
        vector_queries=[VectorizedQuery(vector=query_embedding, k_nearest_neighbors=top_k, fields="embedding")],
        select=["id", "title", "filename", "chunk_index", "content"],
        top=top_k
    )
    for i, result in enumerate(results, 1):
        print(f"\n--- Result {i} (Score: {result['@search.score']:.4f}) ---")
        print(f"Source: {result['title']} (chunk {result['chunk_index']})")
        print(f"File: {result['filename']}")
        content_preview = result['content'][:200].replace('\n', ' ')
        print(f"Content: {content_preview}...")

def test_index_stats():
    search_client = SearchClient(endpoint=SEARCH_ENDPOINT, index_name=INDEX_NAME, credential=AzureKeyCredential(SEARCH_API_KEY))
    count = search_client.get_document_count()
    print(f"\nIndex '{INDEX_NAME}' contains {count} documents (chunks)")
    return count

if __name__ == "__main__":
    print("DisputeAI — Search Index Test")
    print("=" * 60)
    count = test_index_stats()
    if count == 0:
        print("\nERROR: Index is empty. Run index_documents.py first.")
        exit(1)
    test_queries = [
        "Customer says they were charged twice for the same purchase",
        "What is the provisional credit timeline for Regulation E disputes?",
        "How do I handle a fraud claim where the card was stolen?",
        "What are the chargeback reason codes for merchandise not received?",
        "When should I escalate a dispute to the Special Investigations Unit?",
    ]
    for query in test_queries:
        test_vector_search(query)
    print(f"\n{'='*60}")
    print("All tests completed successfully!")
    print(f"{'='*60}")
