# backend/verification_service.py

from .models import verification_model, embedding_model
from .vector_store import VectorStore # We need to interact with the vector store logic
import numpy as np
import faiss

def verify_answer(answer: str, source_snippets: list):
    """
    Takes a synthesized answer and its sources, and returns a list of
    claims with their verification status and evidence.
    """
    if not answer or not source_snippets:
        return []

    print("\n--- Starting Verification Process ---")
    
    # 1. Split the answer into individual claims
    claims = verification_model.split_into_claims(answer)
    if not claims:
        return []
    print(f"Split answer into {len(claims)} claims.")

    # 2. Create a temporary, in-memory vector store for the source snippets
    # This allows us to do a fast similarity search for each claim.
    source_embeddings = embedding_model.encode(source_snippets, task="RETRIEVAL_DOCUMENT")
    embedding_dim = len(source_embeddings[0])
    temp_index = faiss.IndexFlatL2(embedding_dim)
    temp_index.add(np.array(source_embeddings).astype("float32"))
    
    verified_claims = []
    
    # 3. Verify each claim
    for claim in claims:
        # Find the most relevant source snippet for this specific claim
        claim_embedding = embedding_model.encode([claim], task="RETRIEVAL_QUERY")[0]
        _, indices = temp_index.search(np.array([claim_embedding]).astype("float32"), k=1)
        
        most_relevant_snippet = source_snippets[indices[0][0]]
        
        # Get the judgement from the verification model
        status = verification_model.verify_claim(claim, most_relevant_snippet)
        
        print(f"Claim: '{claim[:50]}...' -> Status: {status}")
        
        verified_claims.append({
            "claim": claim,
            "status": status,
            "evidence": most_relevant_snippet
        })
        
    print("--- Verification Complete ---")
    return verified_claims