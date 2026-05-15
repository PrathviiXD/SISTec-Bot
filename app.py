import streamlit as st
import os
from utils.pdf_loader import load_and_chunk_pdfs
from utils.web_scraper import load_and_chunk_website
from utils.rag_pipeline import create_vector_db, load_vector_db, retrieve, get_gemini_response

# Flagship App Configuration
st.set_page_config(page_title="SISTec Bot", page_icon="🎓", layout="wide", initial_sidebar_state="expanded")

# Inject Custom CSS for Premium Design
st.markdown("""
<style>
    /* Global Styles */
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
    }
    
    /* Header Aesthetics */
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #FF416C, #FF4B2B);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6c757d;
        margin-bottom: 2rem;
    }

    /* Custom CSS for Source Cards */
    .source-card {
        background-color: #f8f9fa;
        border-left: 5px solid #FF4B2B;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        color: #333;
    }
    .source-card-dark {
        background-color: #1e1e1e;
        border-left: 5px solid #FF4B2B;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        color: #ddd;
    }
    
    .confidence-badge {
        display: inline-block;
        padding: 0.25em 0.6em;
        font-size: 0.85em;
        font-weight: 700;
        line-height: 1;
        text-align: center;
        white-space: nowrap;
        vertical-align: baseline;
        border-radius: 0.375rem;
        background-color: #28a745;
        color: white;
        margin-left: 10px;
    }
    
    /* Suggested Questions Buttons */
    .stButton>button {
        border-radius: 20px;
        border: 1px solid #FF4B2B;
        color: #FF4B2B;
        background-color: transparent;
        transition: all 0.3s ease;
        width: 100%;
        margin-bottom: 10px;
    }
    .stButton>button:hover {
        background-color: #FF4B2B;
        color: white;
        border-color: #FF4B2B;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(255, 75, 43, 0.2);
    }
    
    /* Expander override */
    .streamlit-expanderHeader {
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Main Title Area
st.markdown('<div class="main-header">🎓 SISTec AI Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Ask anything about Sagar Institute of Science and Technology - admissions, departments, placements, and more!</div>', unsafe_allow_html=True)

# UI Polish: Sidebar for configuration
with st.sidebar:
    st.image("https://www.sistec.ac.in/assets/images/logo.png", width=200) # Assuming this is a valid logo URL or use placeholder
    st.title("⚙️ Control Panel")
    import os
    # Default to Streamlit secrets (Secure integration), fallback to env
    try:
        default_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        default_key = os.getenv("GEMINI_API_KEY", "")
        
    gemini_api_key = st.text_input("🔑 Gemini API Key", value=default_key, type="password", help="Enter your Google Gemini API Key to power the AI")
    
    st.markdown("### 🔎 Search Filters")
    department_filter = st.selectbox(
        "Department Specific",
        ["All", "Computer Science (CSE)", "Artificial Intelligence (AIML)", "Mechanical", "Civil", "Electronics (EC)", "Electrical (EE)"]
    )
    
    st.markdown("---")
    st.subheader("📚 Knowledge Base")
    
    if os.path.exists(os.path.join("embeddings", "faiss_index.bin")):
        st.success("✅ Knowledge Base is Active")
    else:
        st.warning("⚠️ Knowledge Base Offline")
        
    if st.button("🔄 Sync Data (PDFs & Web)", use_container_width=True):
        with st.spinner("Processing PDFs and Scraping Website..."):
            os.makedirs("data", exist_ok=True)
            pdf_chunks = load_and_chunk_pdfs("data")
            
            # Key SISTec URLs to scrape
            urls = [
                "https://www.sistec.ac.in/",
                "https://www.sistec.ac.in/computer-science-and-engineering.aspx",
                "https://www.sistec.ac.in/artificial-intelligence-and-machine-learning.aspx",
                "https://www.sistec.ac.in/mechanical-engineering.aspx",
                "https://www.sistec.ac.in/training-and-placement.aspx",
                "https://www.sistec.ac.in/hostel-facilities.aspx",
                "https://www.sistec.ac.in/admissions-process.aspx"
            ]
            web_chunks = load_and_chunk_website(urls)
            
            all_chunks = pdf_chunks + web_chunks
            
            if all_chunks:
                create_vector_db(all_chunks)
                st.success(f"Successfully processed {len(all_chunks)} chunks! ({len(pdf_chunks)} from PDFs, {len(web_chunks)} from Web)")
                st.rerun()
            else:
                st.error("No data found to process. Please check your URLs and PDFs.")

# Bonus Features: Suggested Questions
st.markdown("#### ✨ Suggested Queries")
cols = st.columns(4)
suggested_questions = [
    "What is the admission process?",
    "Tell me about placements statistics.",
    "What are the hostel facilities like?",
    "Courses offered in CSE department?"
]

# We use a session state variable to trigger sending a suggested question
if "prompt" not in st.session_state:
    st.session_state.prompt = None

for i, col in enumerate(cols):
    if col.button(suggested_questions[i]):
        st.session_state.prompt = suggested_questions[i]

st.markdown("---")

# Bonus Features: Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Map selected department to search filter term
filter_term = "All"
if department_filter != "All":
    if "CSE" in department_filter: filter_term = "cse"
    elif "AIML" in department_filter: filter_term = "aiml"
    elif "Mechanical" in department_filter: filter_term = "mechanical"
    elif "Civil" in department_filter: filter_term = "civil"
    elif "Electronics" in department_filter: filter_term = "electronics"
    elif "Electrical" in department_filter: filter_term = "electrical"
    else: filter_term = department_filter

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("📚 View Sources & Confidence"):
                for source in message["sources"]:
                    conf = source.get('confidence', 0)
                    color = "green" if conf > 75 else "orange" if conf > 50 else "red"
                    
                    st.markdown(f"""
                    <div style="background: rgba(128,128,128,0.1); padding: 10px; border-radius: 5px; margin-bottom: 10px; border-left: 4px solid {color};">
                        <strong>📄 {source['source']}</strong> (Page {source['page']})
                        <span style="float: right; font-weight: bold; color: {color};">Confidence: {conf}%</span><br/>
                        <span style="font-size: 0.9em; color: gray;">{source['text'][:300]}...</span>
                    </div>
                    """, unsafe_allow_html=True)

# Accept user input
prompt = st.chat_input("💬 Ask anything about SISTec...")

# If a suggested question was clicked, override the prompt
if st.session_state.prompt:
    prompt = st.session_state.prompt
    st.session_state.prompt = None

if prompt:
    if not gemini_api_key:
        st.error("🚨 Please enter your Gemini API Key in the sidebar to continue.")
    else:
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
            
        index, chunks = load_vector_db()
        
        if not index:
            st.error("🚨 Knowledge base not built yet. Please click 'Sync Data' in the sidebar.")
        else:
            with st.chat_message("assistant"):
                with st.spinner("🤖 Analyzing SISTec Knowledge Base..."):
                    relevant_chunks = retrieve(prompt, index, chunks, top_k=4, department_filter=filter_term)
                    
                    if relevant_chunks:
                        # Combine text for context
                        context = "\n\n".join([f"Source: {c['source']} (Page {c['page']})\nContent:\n{c['text']}" for c in relevant_chunks])
                        
                        # Get AI response
                        response = get_gemini_response(prompt, context, gemini_api_key)
                        st.markdown(response)
                        
                        # Display sources prominently with Flagship UI
                        st.markdown("### 📚 Verified Sources")
                        for chunk in relevant_chunks:
                            conf = chunk.get('confidence', 0)
                            color = "green" if conf > 75 else "orange" if conf > 50 else "red"
                            
                            st.markdown(f"""
                            <div style="background: rgba(128,128,128,0.1); padding: 15px; border-radius: 8px; margin-bottom: 10px; border-left: 5px solid {color}; box-shadow: 0 2px 4px rgba(0,0,0,0.05);">
                                <strong>📄 {chunk['source']}</strong> 
                                <span style="background: #e9ecef; color: #495057; padding: 2px 6px; border-radius: 4px; font-size: 0.8em; margin-left: 10px;">Page {chunk['page']}</span>
                                <span style="float: right; background: {color}; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.8em; font-weight: bold;">{conf}% Match</span>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            with st.expander(f"👁️ Read Exact Excerpt"):
                                st.write(chunk['text'])
                        
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": response,
                            "sources": relevant_chunks
                        })
                    else:
                        response = "I couldn't find any relevant information in my knowledge base. Try adjusting your search or the Department filter."
                        st.markdown(response)
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": response,
                            "sources": []
                        })
