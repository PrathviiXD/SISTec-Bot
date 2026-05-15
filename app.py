import streamlit as st
import os
from utils.pdf_loader import load_and_chunk_pdfs
from utils.rag_pipeline import create_vector_db, load_vector_db, retrieve, get_gemini_response

st.set_page_config(page_title="SISTec Bot", page_icon="🎓", layout="wide")

# UI Polish: Sidebar for configuration
with st.sidebar:
    st.title("⚙️ Configuration")
    gemini_api_key = st.text_input("Enter Gemini API Key", type="password")
    
    st.markdown("---")
    st.subheader("Knowledge Base Status")
    
    if os.path.exists(os.path.join("embeddings", "faiss_index.bin")):
        st.success("✅ Vector Database Loaded")
    else:
        st.warning("⚠️ No Vector DB found.")
        
    if st.button("Rebuild Knowledge Base (from /data)"):
        with st.spinner("Processing PDFs and generating embeddings..."):
            os.makedirs("data", exist_ok=True)
            chunks = load_and_chunk_pdfs("data")
            if chunks:
                create_vector_db(chunks)
                st.success(f"Successfully processed {len(chunks)} chunks!")
                st.rerun()
            else:
                st.error("No PDFs found in the 'data' directory or they are empty.")

# Main content
st.title("🎓 SISTec AI Assistant")
st.markdown("Ask anything about SISTec - admissions, departments, placements, and more!")

# Bonus Features: Suggested Questions
st.markdown("### Suggested Questions")
cols = st.columns(4)
suggested_questions = [
    "What is the admission process?",
    "Tell me about placements.",
    "What are the hostel fees?",
    "Courses offered in CSE?"
]

# We use a session state variable to trigger sending a suggested question
if "prompt" not in st.session_state:
    st.session_state.prompt = None

for i, col in enumerate(cols):
    if col.button(suggested_questions[i]):
        st.session_state.prompt = suggested_questions[i]

# Bonus Features: Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.caption(f"📄 **{source['source']}** (Page {source['page']})")
                    st.text(source['text'][:200] + "...")

# Accept user input
prompt = st.chat_input("Ask anything about SISTec...")

# If a suggested question was clicked, override the prompt
if st.session_state.prompt:
    prompt = st.session_state.prompt
    st.session_state.prompt = None

if prompt:
    if not gemini_api_key:
        st.error("Please enter your Gemini API Key in the sidebar.")
    else:
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
            
        index, chunks = load_vector_db()
        
        if not index:
            st.error("Knowledge base not built yet. Please put PDFs in 'data' directory and click 'Rebuild Knowledge Base' in the sidebar.")
        else:
            with st.chat_message("assistant"):
                with st.spinner("Searching knowledge base..."):
                    relevant_chunks = retrieve(prompt, index, chunks)
                    
                    if relevant_chunks:
                        # Combine text for context
                        context = "\n\n".join([f"Source: {c['source']} (Page {c['page']})\nContent:\n{c['text']}" for c in relevant_chunks])
                        
                        # Get AI response
                        response = get_gemini_response(prompt, context, gemini_api_key)
                        st.markdown(response)
                        
                        # Display sources prominently
                        st.markdown("### 📚 Sources")
                        for i, chunk in enumerate(relevant_chunks):
                            st.info(f"**{chunk['source']}** → Page {chunk['page']}")
                            with st.expander(f"View extracted text from {chunk['source']} (Page {chunk['page']})"):
                                st.write(chunk['text'])
                        
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": response,
                            "sources": relevant_chunks
                        })
                    else:
                        response = "I couldn't find any relevant information in my knowledge base."
                        st.markdown(response)
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": response,
                            "sources": []
                        })
