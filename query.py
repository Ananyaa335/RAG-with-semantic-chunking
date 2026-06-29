from sentence_transformers import SentenceTransformer
import chromadb

# --- Embedding model (same one) ---
embedder = SentenceTransformer("all-MiniLM-L6-v2")

class LocalEmbedding:
 def __init__(self):
    self.embedder=embedder
 def name(self):
   return "custom_embedding"
 def embed_query(self, input):
#  """Called during querying"""
    return self.embedder.encode(input).tolist()

 def embed_documents(self, input):
#  """Called during indexing"""
    return self.embedder.encode(input).tolist()
 def __call__(self, input):
    
    return self.embedder.encode(input).tolist()

# --- Load ChromaDB ---
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="my_docs", embedding_function=LocalEmbedding())

# --- Ask a question ---
query = input("Ask a question: ")
results = collection.query(query_texts= query, n_results=3)

print("\n--- Relevant chunks ---")
for i in range(len(results['documents'])):
 doc = results['documents'][i]
 metadata = results['metadatas'][i]
 distance = results['distances'][i]
 print(f"\n--- Chunk {i + 1} (distance: {distance:.4f}) ---")
 print(f"Source: {metadata['source']} | Page: {metadata['page']}")
 print(f"Content: {doc[:300]}...") # Displays the first 300 characters of the chunk