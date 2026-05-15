import os
import pypdf

def extract_text_from_pdfs(data_dir):
    documents = []
    if not os.path.exists(data_dir):
        return documents
        
    for filename in os.listdir(data_dir):
        if filename.endswith(".pdf"):
            filepath = os.path.join(data_dir, filename)
            try:
                reader = pypdf.PdfReader(filepath)
                for page_num, page in enumerate(reader.pages):
                    text = page.extract_text()
                    if text:
                        documents.append({
                            "text": text,
                            "source": filename,
                            "page": page_num + 1
                        })
            except Exception as e:
                print(f"Error reading {filename}: {e}")
    return documents

def chunk_text(documents, chunk_size=1000, overlap=200):
    chunks = []
    for doc in documents:
        text = doc["text"]
        source = doc["source"]
        page = doc["page"]
        
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + chunk_size
            chunk_text = text[start:end]
            chunks.append({
                "text": chunk_text,
                "source": source,
                "page": page
            })
            start += chunk_size - overlap
            
    return chunks

def load_and_chunk_pdfs(data_dir):
    docs = extract_text_from_pdfs(data_dir)
    return chunk_text(docs)
