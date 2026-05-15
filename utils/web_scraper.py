import requests
from bs4 import BeautifulSoup

def scrape_website(url):
    try:
        # Using a generic User-Agent to prevent getting blocked
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'
        }
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove script and style elements that contain non-visible text
        for script in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            script.extract()
            
        # Get text
        text = soup.get_text(separator=' ', strip=True)
        
        # Basic cleanup of multiple spaces
        import re
        text = re.sub(r'\s+', ' ', text)
        
        return text
    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return ""

def load_and_chunk_website(urls, chunk_size=1000, overlap=200):
    documents = []
    for url in urls:
        print(f"Scraping: {url}")
        text = scrape_website(url)
        if text and len(text) > 50: # Ensure we actually got some text
            documents.append({
                "text": text,
                "source": url,
                "page": "Website"
            })
            
    # Chunking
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
