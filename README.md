# RAG-with-semantic-chunking

Here’s the technology breakdown based on the code in your RAG project:

Functionality and Technologies used:
Load source documents:	Python and LangChain Community’s PyPDFLoader to read data/Cloud Computing.pdf page by page.

Create embeddings:	Sentence Transformers using the all-MiniLM-L6-v2 model to turn sentences, chunks, and queries into vectors.

Semantic chunking:	Custom Python code compares adjacent sentence embeddings using NumPy cosine similarity. A threshold of 0.5 determines whether sentences are grouped together.

Keep document metadata:	Page content and metadata from the PDF loader; each stored chunk is associated with its source and page number.

Store and retrieve chunks:	ChromaDB with a persistent local database in chroma_db. The query script asks for the three nearest matching chunks.

Ask questions and show results:	A basic command-line interface using Python’s input() and print(). It displays each result’s distance, source, page, and a text excerpt.
