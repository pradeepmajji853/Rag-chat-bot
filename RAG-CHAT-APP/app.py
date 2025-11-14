import streamlit as st
from dotenv import load_dotenv
from rag_utils import extract_text_from_pdf, chunk_text
from qdrant_setup import create_fresh_vector_store, create_ephemeral_vector_store
from langgraph_agent import build_rag_agent
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from datetime import datetime

load_dotenv()
st.set_page_config(page_title="PDF Chat AI", page_icon="📄", layout="wide")

# Premium Dark Theme Styles - Enhanced Version
st.markdown(
    """
    <style>
    /* Global resets & base */
    .stApp { 
        background: linear-gradient(135deg, #0a0b0d 0%, #0d0f13 100%);
        color: #e5e7eb;
    }
    .app-container { 
        max-width: 920px; 
        margin: 0 auto; 
        padding: 0 20px;
    }
    
    /* Header with enhanced gradient and glow */
    .header {
        position: sticky; 
        top: 0; 
        z-index: 999; 
        background: linear-gradient(180deg, rgba(10,11,13,0.98) 0%, rgba(13,15,19,0.95) 100%);
        backdrop-filter: blur(20px);
        padding: 20px 0; 
        border-bottom: 1px solid rgba(99, 102, 241, 0.1);
        box-shadow: 0 4px 24px rgba(0,0,0,0.4), 0 1px 0 rgba(99, 102, 241, 0.05);
        margin-bottom: 24px;
    }
    .title { 
        font-size: 24px; 
        font-weight: 700; 
        background: linear-gradient(135deg, #f9fafb 0%, #a5b4fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.02em;
        margin-bottom: 4px;
    }
    .subtle { 
        color: #9ca3af; 
        font-size: 13px; 
        margin-top: 4px;
        letter-spacing: 0.01em;
    }

    /* Modern Cards with enhanced shadows */
    .upload-card {
        border: 1px solid rgba(99, 102, 241, 0.1);
        border-radius: 16px;
        padding: 24px;
        background: linear-gradient(135deg, rgba(17,19,24,0.95) 0%, rgba(15,17,21,0.95) 100%);
        box-shadow: 0 8px 32px rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.03);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        margin-bottom: 20px;
    }
    .upload-card:hover {
        border-color: rgba(99, 102, 241, 0.2);
        box-shadow: 0 12px 48px rgba(0,0,0,0.6), 0 0 0 1px rgba(99, 102, 241, 0.1);
        transform: translateY(-2px);
    }
    .summ-card {
        border: 1px solid rgba(99, 102, 241, 0.15);
        padding: 24px;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(15,17,21,0.95) 0%, rgba(13,15,19,0.95) 100%);
        box-shadow: 0 4px 24px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.02);
        margin-bottom: 20px;
        transition: all 0.3s ease;
    }
    .summ-card:hover {
        box-shadow: 0 8px 32px rgba(0,0,0,0.5);
    }

    /* Chat Input with enhanced glow */
    div[data-testid="stChatInput"] {
        position: sticky;
        bottom: 0;
        background: linear-gradient(180deg, rgba(10,11,13,0) 0%, rgba(10,11,13,0.9) 10%, #0a0b0d 30%);
        padding-top: 32px;
        padding-bottom: 16px;
        z-index: 100;
    }
    div[data-testid="stChatInput"] textarea {
        border-radius: 28px !important;
        border: 1.5px solid rgba(99, 102, 241, 0.15) !important;
        background: rgba(15,17,21,0.95) !important;
        box-shadow: 0 8px 32px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.03) !important;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
        font-size: 15px !important;
        padding: 16px 24px !important;
        color: #e5e7eb !important;
    }
    div[data-testid="stChatInput"] textarea:focus {
        border-color: rgba(99, 102, 241, 0.4) !important;
        box-shadow: 0 8px 48px rgba(0,0,0,0.6), 0 0 0 3px rgba(99, 102, 241, 0.1), inset 0 1px 0 rgba(255,255,255,0.05) !important;
        background: rgba(17,19,24,0.98) !important;
    }
    div[data-testid="stChatInput"] button {
        border-radius: 24px !important;
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.3) !important;
    }
    div[data-testid="stChatInput"] button:hover {
        transform: scale(1.05) translateY(-1px) !important;
        box-shadow: 0 8px 24px rgba(99, 102, 241, 0.5) !important;
        background: linear-gradient(135deg, #818cf8 0%, #6366f1 100%) !important;
    }

    /* Premium Sidebar with better visual hierarchy */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a0b0d 0%, #0d0f13 50%, #0a0b0d 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.08);
        box-shadow: 4px 0 24px rgba(0,0,0,0.3);
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 24px;
        padding-left: 16px;
        padding-right: 16px;
    }
    section[data-testid="stSidebar"] .stButton > button {
        font-size: 14px !important;
        padding: 10px 16px !important;
        margin-bottom: 8px !important;
    }

    /* Chat message bubbles with better spacing */
    div[data-testid="stChatMessage"] {
        background: transparent !important;
        padding: 20px 0 !important;
        margin: 8px 0 !important;
    }
    div[data-testid="stChatMessage"][data-testid*="user"] {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.08) 0%, rgba(79, 70, 229, 0.05) 100%) !important;
        border-radius: 20px;
        padding: 20px !important;
        margin: 12px 0;
        border: 1px solid rgba(99, 102, 241, 0.1);
        box-shadow: 0 4px 16px rgba(0,0,0,0.2);
    }
    div[data-testid="stChatMessage"]:not([data-testid*="user"]) {
        background: linear-gradient(135deg, rgba(255,255,255,0.02) 0%, rgba(255,255,255,0.01) 100%) !important;
        border-radius: 20px;
        padding: 20px !important;
        margin: 12px 0;
        border: 1px solid rgba(255,255,255,0.05);
        box-shadow: 0 4px 16px rgba(0,0,0,0.2);
    }

    /* Code blocks with enhanced style */
    pre, code {
        background: linear-gradient(135deg, #0d0f13 0%, #0a0b0d 100%) !important;
        border: 1px solid rgba(99, 102, 241, 0.1);
        color: #f3f4f6;
        font-family: 'SF Mono', 'Monaco', 'Inconsolata', 'Fira Code', 'Consolas', monospace !important;
    }
    pre {
        padding: 16px 20px;
        border-radius: 14px;
        overflow-x: auto;
        box-shadow: inset 0 2px 12px rgba(0,0,0,0.4);
        line-height: 1.6;
    }
    code { 
        padding: 3px 10px; 
        border-radius: 8px;
        font-size: 0.9em;
    }

    /* Enhanced Buttons */
    .stButton > button {
        border-radius: 12px !important;
        border: 1px solid rgba(99, 102, 241, 0.15) !important;
        background: linear-gradient(135deg, rgba(17,19,24,0.95) 0%, rgba(15,17,21,0.95) 100%) !important;
        color: #f3f4f6 !important;
        font-weight: 500 !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 2px 12px rgba(0,0,0,0.3), inset 0 1px 0 rgba(255,255,255,0.02) !important;
        padding: 10px 18px !important;
    }
    .stButton > button:hover {
        border-color: rgba(99, 102, 241, 0.3) !important;
        background: linear-gradient(135deg, rgba(22,24,29,0.98) 0%, rgba(18,19,23,0.98) 100%) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(0,0,0,0.4), 0 0 0 1px rgba(99, 102, 241, 0.2) !important;
    }
    .stButton > button:active {
        transform: translateY(0) !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3) !important;
    }

    /* Download button with emerald gradient */
    .stDownloadButton > button {
        border-radius: 12px !important;
        background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
        color: white !important;
        border: none !important;
        font-weight: 600 !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 16px rgba(16, 185, 129, 0.3) !important;
        padding: 10px 18px !important;
    }
    .stDownloadButton > button:hover {
        background: linear-gradient(135deg, #34d399 0%, #10b981 100%) !important;
        box-shadow: 0 8px 24px rgba(16, 185, 129, 0.4) !important;
        transform: translateY(-2px) !important;
    }

    /* Text input styling */
    .stTextInput > div > div > input {
        border-radius: 12px !important;
        border: 1px solid rgba(99, 102, 241, 0.15) !important;
        background: rgba(15,17,21,0.95) !important;
        color: #f3f4f6 !important;
        transition: all 0.3s ease !important;
        padding: 12px 16px !important;
        box-shadow: inset 0 2px 8px rgba(0,0,0,0.2) !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: rgba(99, 102, 241, 0.4) !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.1), inset 0 2px 8px rgba(0,0,0,0.3) !important;
        background: rgba(17,19,24,0.98) !important;
    }

    /* File uploader with animated dashed border */
    section[data-testid="stFileUploader"] {
        border-radius: 16px;
        border: 2px dashed rgba(99, 102, 241, 0.2) !important;
        background: linear-gradient(135deg, rgba(255,255,255,0.02) 0%, rgba(255,255,255,0.01) 100%);
        padding: 32px;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    }
    section[data-testid="stFileUploader"]:hover {
        border-color: rgba(99, 102, 241, 0.4) !important;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.03) 0%, rgba(79, 70, 229, 0.02) 100%);
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.1);
    }

    /* Timestamps with better styling */
    .msg-time {
        color: #9ca3af;
        font-size: 11px;
        margin-bottom: 8px;
        font-weight: 600;
        letter-spacing: 0.02em;
        text-transform: uppercase;
        opacity: 0.7;
    }

    /* Enhanced Scrollbar */
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-track { 
        background: #0a0b0d;
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, rgba(99, 102, 241, 0.3) 0%, rgba(79, 70, 229, 0.3) 100%);
        border-radius: 10px;
        border: 2px solid #0a0b0d;
        transition: background 0.3s ease;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, rgba(99, 102, 241, 0.5) 0%, rgba(79, 70, 229, 0.5) 100%);
    }

    /* Captions with better readability */
    .stCaption {
        color: #9ca3af !important;
        font-size: 13px !important;
        line-height: 1.5 !important;
    }

    /* Markdown improvements */
    .element-container p {
        line-height: 1.7;
        color: #e5e7eb;
        margin-bottom: 12px;
    }
    .element-container h1, .element-container h2, .element-container h3 {
        color: #f9fafb;
        font-weight: 600;
        margin-top: 24px;
        margin-bottom: 12px;
        letter-spacing: -0.01em;
    }
    .element-container h1 { font-size: 2em; }
    .element-container h2 { font-size: 1.5em; }
    .element-container h3 { font-size: 1.25em; }
    .element-container ul, .element-container ol {
        color: #d1d5db;
        line-height: 1.8;
        padding-left: 24px;
    }
    .element-container li {
        margin-bottom: 6px;
    }
    .element-container a {
        color: #818cf8;
        text-decoration: none;
        border-bottom: 1px solid rgba(129, 140, 248, 0.3);
        transition: all 0.2s ease;
    }
    .element-container a:hover {
        color: #a5b4fc;
        border-bottom-color: rgba(165, 180, 252, 0.5);
    }

    /* Enhanced Spinner */
    .stSpinner > div {
        border-color: rgba(99, 102, 241, 0.2) rgba(99, 102, 241, 0.2) rgba(99, 102, 241, 0.2) #6366f1 !important;
    }

    /* Dividers */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent 0%, rgba(99, 102, 241, 0.2) 50%, transparent 100%);
        margin: 24px 0;
    }

    /* Toast notifications */
    .stToast {
        background: linear-gradient(135deg, rgba(17,19,24,0.98) 0%, rgba(15,17,21,0.98) 100%) !important;
        border: 1px solid rgba(99, 102, 241, 0.2) !important;
        border-radius: 12px !important;
        box-shadow: 0 8px 32px rgba(0,0,0,0.5) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Remove all authentication: no gating, public access.
# Session state for multi-chat
if "conversations" not in st.session_state:
    st.session_state.conversations = []
if "active_idx" not in st.session_state:
    st.session_state.active_idx = None
if "last_question" not in st.session_state:
    st.session_state.last_question = {}

# Helpers
def new_conversation(title: str | None = None):
    if title is None:
        count = len(st.session_state.conversations) + 1
        title = f"Chat {count}"
    vstore = create_ephemeral_vector_store()
    retriever = vstore.as_retriever()
    agent = build_rag_agent(retriever=retriever)
    convo = {"title": title, "chat": [], "summary": None, "pdf_name": None, "vector_store": vstore, "retriever": retriever, "agent": agent}
    st.session_state.conversations.insert(0, convo)
    st.session_state.active_idx = 0

if st.session_state.active_idx is None and not st.session_state.conversations:
    new_conversation()

# Sidebar with premium styling
with st.sidebar:
    st.markdown('''
        <div style="
            font-weight: 800; 
            font-size: 22px; 
            letter-spacing: 1.5px; 
            text-transform: uppercase; 
            background: linear-gradient(135deg, #f9fafb 0%, #a5b4fc 50%, #818cf8 100%);
            -webkit-background-clip: text; 
            -webkit-text-fill-color: transparent;
            margin: 8px 0 20px; 
            padding-bottom: 16px; 
            border-bottom: 2px solid rgba(99, 102, 241, 0.15);
            text-align: center;
            text-shadow: 0 0 30px rgba(99, 102, 241, 0.3);
        ">
        crash coders
        </div>
    ''', unsafe_allow_html=True)
    
    if st.button("New Chat", use_container_width=True, type="primary"):
        new_conversation(); st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Your Conversations")
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    
    for idx, convo in enumerate(st.session_state.conversations):
        label = convo.get("title") or "Untitled"
        if st.button(label, key=f"chat_{idx}", use_container_width=True):
            st.session_state.active_idx = idx; st.rerun()
    
    # Manage active chat section
    if st.session_state.conversations:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.caption("Manage Active Chat")
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        active_idx = st.session_state.active_idx
        active = st.session_state.conversations[active_idx]
        new_title = st.text_input("Rename", value=active.get("title") or "Untitled", key=f"rename_{active_idx}", label_visibility="collapsed", placeholder="Chat name...")
        if new_title.strip() and new_title != active.get("title"):
            active["title"] = new_title.strip()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Delete", type="secondary", use_container_width=True):
                del st.session_state.conversations[active_idx]
                if st.session_state.conversations:
                    st.session_state.active_idx = 0
                else:
                    new_conversation()
                st.rerun()
        with col2:
            if st.button("Clear", use_container_width=True):
                active.update({"chat": [], "summary": None, "pdf_name": None})
                active["vector_store"] = create_ephemeral_vector_store()
                active["retriever"] = active["vector_store"].as_retriever()
                active["agent"] = build_rag_agent(retriever=active["retriever"])
                st.rerun()

# Active conversation
active = st.session_state.conversations[st.session_state.active_idx]

# Header with gradient title
with st.container():
    st.markdown('''
        <div class="header">
            <div class="app-container">
                <div class="title">PDF Chat AI</div>
                <div class="subtle">Intelligent document analysis powered by AI</div>
            </div>
        </div>
    ''', unsafe_allow_html=True)

st.markdown('<div class="app-container">', unsafe_allow_html=True)

# Upload & auto-summarize with better UI
with st.container():
    st.markdown('<div class="upload-card">', unsafe_allow_html=True)
    st.markdown("### Upload Document")
    st.caption("Upload a PDF file to get started. The AI will automatically extract and summarize the content.")
    pdf_file = st.file_uploader("Choose PDF", type=["pdf"], label_visibility="collapsed", key=f"uploader_{st.session_state.active_idx}")
    st.markdown('</div>', unsafe_allow_html=True)

if pdf_file is not None:
    new_name = pdf_file.name
    should_process = (active["pdf_name"] != new_name) or (active["summary"] is None)
    if should_process:
        with st.spinner("Extracting, indexing, and summarizing..."):
            text = extract_text_from_pdf(pdf_file)
            chunks = chunk_text(text)
            active["vector_store"] = create_ephemeral_vector_store()
            active["vector_store"].add_texts(chunks)
            active["retriever"] = active["vector_store"].as_retriever()
            active["agent"] = build_rag_agent(retriever=active["retriever"])
            active["pdf_name"] = new_name
            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            llm = ChatOpenAI(model=model, api_key=os.getenv("OPENAI_API_KEY"))
            prompt = ChatPromptTemplate.from_template("""
                You are a concise analyst. Provide a short, clear summary (6-10 bullet points) of the document content below.
                Use only plain text bullets with hyphens. Avoid extra commentary.

                Document content:
                {doc}
                """)
            chain = prompt | llm | StrOutputParser()
            sample = "\n\n".join(chunks[:8]) if chunks else ""
            active["summary"] = chain.invoke({"doc": sample}) if sample else "No content extracted."
            try:
                import os as _os
                base = _os.path.splitext(new_name)[0]
                if base:
                    active["title"] = base
            except Exception:
                pass

# Summary card with enhanced design
if active.get("summary"):
    with st.container():
        st.markdown('<div class="summ-card">', unsafe_allow_html=True)
        st.markdown(f"### Summary: {active.get('pdf_name') or 'document'}")
        st.markdown(active["summary"]) 
        col1, col2 = st.columns([1, 3])
        with col1:
            st.download_button(
                label="Download", 
                data=active["summary"], 
                file_name=f"{(active.get('title') or 'summary').replace(' ', '_')}.txt", 
                mime="text/plain", 
                key=f"dl_{st.session_state.active_idx}",
                use_container_width=True
            )
        st.markdown('</div>', unsafe_allow_html=True)

# Chat history with improved feedback buttons
for i, msg in enumerate(active["chat"]):
    avatar = "U" if msg["role"] == "user" else "AI"
    with st.chat_message("user" if msg["role"] == "user" else "assistant", avatar=avatar):
        if msg.get("time"):
            st.markdown(f"<div class='msg-time'>{msg['time']}</div>", unsafe_allow_html=True)
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            col_a1, col_a2, col_a3, _ = st.columns([0.12, 0.12, 0.12, 0.64])
            with col_a1:
                if st.button("Good", key=f"up_{st.session_state.active_idx}_{i}", help="Good response"):
                    msg["feedback"] = "up"
                    st.toast("Thanks for your feedback!")
            with col_a2:
                if st.button("Poor", key=f"down_{st.session_state.active_idx}_{i}", help="Poor response"):
                    msg["feedback"] = "down"
                    st.toast("Thanks for your feedback!")
            with col_a3:
                if st.button("Copy", key=f"copy_{st.session_state.active_idx}_{i}", help="Copy to clipboard"):
                    st.toast("Copied to clipboard!")

# Input
prompt = st.chat_input("Ask anything about the uploaded PDF...", disabled=active.get("summary") is None)
if prompt:
    now = datetime.now().strftime("%H:%M")
    active["chat"].append({"role": "user", "content": prompt, "time": now})
    st.session_state.last_question[st.session_state.active_idx] = prompt
    with st.chat_message("assistant", avatar="AI"):
        with st.spinner("Thinking..."):
            result = active["agent"].invoke({"question": prompt})
            answer = result.get("response", "No response.")
            st.markdown(answer)
    active["chat"].append({"role": "assistant", "content": answer, "time": datetime.now().strftime("%H:%M")})
    st.rerun()

# Regenerate
last_q = st.session_state.last_question.get(st.session_state.active_idx)
if last_q and any(m["role"] == "assistant" for m in active["chat"]):
    if st.button("Regenerate response", key=f"regen_{st.session_state.active_idx}"):
        last_ai_idx = max(idx for idx, m in enumerate(active["chat"]) if m["role"] == "assistant")
        with st.chat_message("assistant", avatar="AI"):
            with st.spinner("Regenerating..."):
                result = active["agent"].invoke({"question": last_q})
                new_answer = result.get("response", "No response.")
                st.markdown(new_answer)
        active["chat"][last_ai_idx]["content"] = new_answer
        active["chat"][last_ai_idx]["time"] = datetime.now().strftime("%H:%M")
        st.rerun()

st.caption("Chat may make mistakes. Consider checking important information.")

st.markdown('</div>', unsafe_allow_html=True)
