
from langchain_community.document_loaders import PyPDFLoader
from sentence_transformers import SentenceTransformer
import chromadb
import numpy as np

# --- Embedding model ---
embedder = SentenceTransformer("all-MiniLM-L6-v2")

class LocalEmbedding:
 
 def name(self):
    return "custom_embedding"
 def embed_query(self, input):
#  """Called during querying"""
    return embedder.encode(input).tolist()

 def embed_documents(self, input):
#  """Called during indexing"""
    return embedder.encode(input).tolist()
 def __call__(self, input):
    return embedder.encode(input).tolist()

# --- Custom Semantic Chunker ---
def semantic_chunk(text, threshold=0.5):
 sentences = text.replace("\n", " ").split(". ")
 sentences = [s.strip() + "." for s in sentences if len(s.strip()) > 5]

 if not sentences:
    return []
 if len(sentences) == 1:
    return sentences

 embeddings = embedder.encode(sentences)

 chunks = []
 current_chunk = sentences

 for i in range(1, len(sentences)):
    similarity = np.dot(embeddings[i], embeddings[i-1]) / (
        np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i-1])
    )
    if similarity >= threshold:
        current_chunk.append(sentences[i])
    else:
        chunks.append(" ".join(current_chunk))
        current_chunk = sentences[i]
    chunks.append(" ".join(current_chunk))
#  current_chunk = sentences[i]
    return chunks

# --- Load PDF ---
loader = PyPDFLoader("data/Cloud Computing.pdf")
pages = loader.load()
print(f"Loaded {len(pages)} pages")

# --- Chunkwith metadata ---
all_texts = []
all_metadatas = []
all_ids = []
chunk_counter = 0
for page in pages:
    chunk_texts = semantic_chunk(page.page_content, threshold=0.5)
    for chunk_text in chunk_texts:
        all_texts.append(chunk_text)
        all_metadatas.append({
 "source": page.metadata.get("source", "unknown"),
 "page": page.metadata.get("page", 0)
 })
        all_ids.append(f"chunk_{chunk_counter}")
        chunk_counter += 1

print(f"Created {len(all_texts)} semantic chunks")

# --- Store inPure ChromaDB ---
client = chromadb.PersistentClient(path="./chroma_db")

# Delete existing collection if it exists (for re-running)
try:
 client.delete_collection("my_docs")
except Exception as e:
 print(f"Could not delete collection: {e}")

collection = client.create_collection(name="my_docs", embedding_function=LocalEmbedding())
collection.add(documents=all_texts, metadatas=all_metadatas, ids=all_ids)

print(f"Stored {len(all_texts)} chunks in ChromaDB at ./chroma_db")
