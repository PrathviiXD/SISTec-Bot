import os
import faiss
import numpy as np
import pickle
import google.generativeai as genai
from sentence_transformers import SentenceTransformer

# Initialize Embedding Model
# This will be downloaded on first run
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

def create_vector_db(chunks, embeddings_dir="embeddings"):
    if not chunks:
        return None
        
    os.makedirs(embeddings_dir, exist_ok=True)
    
    texts = [chunk["text"] for chunk in chunks]
    
    # Generate embeddings
    embeddings = embedding_model.encode(texts, show_progress_bar=False)
    embeddings = np.array(embeddings).astype('float32')
    
    # Create FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    # Save index and chunks
    faiss.write_index(index, os.path.join(embeddings_dir, "faiss_index.bin"))
    
    with open(os.path.join(embeddings_dir, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)
        
    return index

def load_vector_db(embeddings_dir="embeddings"):
    index_path = os.path.join(embeddings_dir, "faiss_index.bin")
    chunks_path = os.path.join(embeddings_dir, "chunks.pkl")
    
    if os.path.exists(index_path) and os.path.exists(chunks_path):
        index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
        return index, chunks
    return None, None

def retrieve(query, index, chunks, top_k=3):
    query_embedding = embedding_model.encode([query])
    query_embedding = np.array(query_embedding).astype('float32')
    
    distances, indices = index.search(query_embedding, top_k)
    
    results = []
    for i in indices[0]:
        if i != -1 and i < len(chunks):
            results.append(chunks[i])
            
    return results

def get_gemini_response(query, context, api_key):
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-1.5-flash')
    
    prompt = f"""You are a helpful AI assistant for SISTec (Sagar Institute of Science and Technology). 
Use the following pieces of retrieved context to answer the user's question. 
If the answer is not in the context, just say that you don't know based on the provided documents. Don't hallucinate.

Context:
{context}

Question:
{query}

Answer clearly and concisely.
"""
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error connecting to Gemini API: {e}"
