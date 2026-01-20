# backend/vector_store.py

import faiss
import numpy as np
from pathlib import Path
import json

class VectorStore:
    def __init__(self, text_dim: int = 768, image_dim: int = 512):
        self.text_dim = text_dim
        self.image_dim = image_dim
        self.text_index_file = Path("faiss_index_text.bin")
        self.image_index_file = Path("faiss_index_image.bin")
        self.metadata_file = Path("metadata.json")
        
        self.text_index = faiss.IndexFlatL2(self.text_dim)
        self.image_index = faiss.IndexFlatL2(self.image_dim)
        
        self.metadata = {"text": [], "image": []}
        
        self.load_indices()

    def add(self, embeddings: list, content: list, modality: str):
        if not embeddings or modality not in self.metadata: return
        
        index = self.text_index if modality == "text" else self.image_index
        dim = self.text_dim if modality == "text" else self.image_dim
        
        embeddings_np = np.array(embeddings).astype('float32')
        if embeddings_np.shape[1] != dim:
            print(f"Error: Embedding dim ({embeddings_np.shape[1]}) != index dim ({dim}) for modality '{modality}'.")
            return
            
        index.add(embeddings_np)
        self.metadata[modality].extend(content)
        print(f"Added {len(embeddings)} new vectors to '{modality}' index. Total: {index.ntotal}")
        self.save_indices()

    # --- THIS IS THE CORRECTED FUNCTION ---
    def search(self, query_embedding: list, k: int, modality: str):
        if modality not in self.metadata: return [], np.array([])
            
        index = self.text_index if modality == "text" else self.image_index
        metadata_list = self.metadata[modality]
        
        if index.ntotal == 0: return [], np.array([])
            
        query_embedding_np = np.array([query_embedding]).astype('float32')
        distances, indices = index.search(query_embedding_np, k)
        
        valid_indices = [i for i in indices[0] if 0 <= i < len(metadata_list)]
        results = [metadata_list[i] for i in valid_indices]
        
        return results, distances[0]

    def save_indices(self):
        print("Saving indices...")
        faiss.write_index(self.text_index, str(self.text_index_file))
        faiss.write_index(self.image_index, str(self.image_index_file))
        with open(self.metadata_file, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f)

    def load_indices(self):
        if self.text_index_file.exists():
            self.text_index = faiss.read_index(str(self.text_index_file))
        if self.image_index_file.exists():
            self.image_index = faiss.read_index(str(self.image_index_file))
        if self.metadata_file.exists():
            with open(self.metadata_file, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            print(f"Indices loaded. Text vectors: {self.text_index.ntotal}, Image vectors: {self.image_index.ntotal}")

vector_store = VectorStore()