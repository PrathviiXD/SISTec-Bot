import os
from utils.pdf_loader import load_and_chunk_pdfs
from utils.web_scraper import load_and_chunk_website
from utils.rag_pipeline import create_vector_db

print("Starting to build the knowledge base...")
os.makedirs("data", exist_ok=True)
pdf_chunks = load_and_chunk_pdfs("data")
print(f"Loaded {len(pdf_chunks)} chunks from PDFs.")

urls = [
    "https://www.sistec.ac.in/",
    "https://www.sistec.ac.in/computer-science-and-engineering.aspx",
    "https://www.sistec.ac.in/artificial-intelligence-and-machine-learning.aspx",
    "https://www.sistec.ac.in/mechanical-engineering.aspx",
    "https://www.sistec.ac.in/training-and-placement.aspx",
    "https://www.sistec.ac.in/hostel-facilities.aspx",
    "https://www.sistec.ac.in/admissions-process.aspx"
]
print("Scraping website...")
web_chunks = load_and_chunk_website(urls)
print(f"Loaded {len(web_chunks)} chunks from the website.")

all_chunks = pdf_chunks + web_chunks

if all_chunks:
    print("Generating embeddings and building FAISS index...")
    create_vector_db(all_chunks)
    print("Knowledge base built successfully!")
else:
    print("No data found to process.")
