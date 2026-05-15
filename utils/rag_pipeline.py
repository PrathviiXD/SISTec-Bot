import os
import faiss
import numpy as np
import pickle
from google import genai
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

def retrieve(query, index, chunks, top_k=4, department_filter="All"):
    query_embedding = embedding_model.encode([query])
    query_embedding = np.array(query_embedding).astype('float32')
    
    # Search for more results initially to allow for metadata filtering
    # Since our DB is small (hackathon scale), we can safely fetch a large number
    search_k = min(1000, len(chunks))
    distances, indices = index.search(query_embedding, search_k)
    
    results = []
    for dist, i in zip(distances[0], indices[0]):
        if i != -1 and i < len(chunks):
            chunk = chunks[i].copy() # avoid modifying the original chunk permanently
            
            # FAISS L2 distance roughly ranges. A smaller distance is better.
            # Pseudo confidence score mapping
            confidence = max(0, min(100, int((1 - (dist / 2.0)) * 100)))
            chunk["confidence"] = confidence
            
            # Apply department filtering if requested
            if department_filter != "All":
                filter_term = department_filter.lower()
                text_lower = chunk["text"].lower()
                source_lower = chunk["source"].lower()
                
                # Check if the department name appears in the source file name or chunk text
                if filter_term not in text_lower and filter_term not in source_lower:
                    # special case for CSE/AIML abbreviations
                    abbreviations = {"computer science": ["cse"], "artificial intelligence": ["aiml"]}
                    matched = False
                    for full, abbrs in abbreviations.items():
                        if filter_term in full or full in filter_term:
                            for abbr in abbrs:
                                if abbr in text_lower or abbr in source_lower:
                                    matched = True
                    if not matched:
                        continue
            
            results.append(chunk)
            if len(results) >= top_k:
                break
            
    return results

def get_gemini_response(query, context, api_key):
    client = genai.Client(api_key=api_key)
    
    prompt = f"""You are a flagship AI assistant for SISTec (Sagar Institute of Science and Technology). 
Your goal is to provide perfectly accurate, helpful, and highly professional answers based ONLY on the retrieved context.

Use the following pieces of retrieved context to answer the user's question. 
If the answer is not in the context, just say that you don't have enough verified information based on the provided documents. Don't hallucinate.

Context:
{context}

Question:
{query}

Formatting Instructions:
- Answer clearly and concisely.
- Use rich Markdown formatting (bolding, lists, headers) to make the answer look beautiful and readable.
- If listing fees, courses, or timings, use bullet points or tables.
"""
    try:
        response = client.models.generate_content(
            model='gemini-flash-latest',
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"Error connecting to Gemini API: {e}"
