"""
Conversational RAG PDF Chatbot — Modern UI Edition
====================================================
Stack:
  - LangChain 0.3 / langchain-core 0.3
  - LLM      : Groq (llama-3.1-8b-instant, etc.)
  - Embeddings: HuggingFace (all-MiniLM-L6-v2)
  - Vector DB : Chroma (in-memory, no persist)
  - UI        : Streamlit (custom themed)
"""

import os
import tempfile
import time

import streamlit as st

# ── LangChain core ──────────────────────────────────────────────────────────
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

# ── Integrations ────────────────────────────────────────────────────────────
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════════════════════
# THEME / CSS
# ════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    /* App background */
    .stApp {
        background: radial-gradient(circle at 10% 0%, #eef2ff 0%, #f8fafc 35%, #f1f5f9 100%);
    }

    /* Hide default streamlit chrome */
    #MainMenu, footer {visibility: hidden;}

    /* ── Hero header ─────────────────────────────────────────────────── */
    .hero {
        background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 55%, #ec4899 100%);
        border-radius: 20px;
        padding: 28px 34px;
        margin-bottom: 22px;
        box-shadow: 0 10px 30px -10px rgba(79, 70, 229, 0.45);
        position: relative;
        overflow: hidden;
    }
    .hero::after {
        content: "";
        position: absolute;
        top: -40%; right: -10%;
        width: 260px; height: 260px;
        background: rgba(255,255,255,0.12);
        border-radius: 50%;
    }
    .hero h1 {
        color: white;
        font-weight: 800;
        font-size: 1.9rem;
        margin: 0 0 4px 0;
        letter-spacing: -0.5px;
    }
    .hero p {
        color: rgba(255,255,255,0.88);
        font-size: 0.98rem;
        margin: 0;
    }

    /* ── Status pills ─────────────────────────────────────────────────── */
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 8px;
    }
    .pill-green { background: #dcfce7; color: #166534; }
    .pill-amber { background: #fef3c7; color: #92400e; }
    .pill-blue  { background: #dbeafe; color: #1d4ed8; }
    .pill-slate { background: #e2e8f0; color: #334155; }

    /* ── Cards ─────────────────────────────────────────────────────────── */
    .card {
        background: white;
        border-radius: 16px;
        padding: 20px 22px;
        border: 1px solid #eef0f4;
        box-shadow: 0 2px 10px -4px rgba(15, 23, 42, 0.06);
        margin-bottom: 16px;
    }

    /* ── Sidebar ───────────────────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%);
    }
    section[data-testid="stSidebar"] * {
        color: #e0e7ff !important;
    }
    section[data-testid="stSidebar"] .stTextInput input,
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
        background: rgba(255,255,255,0.08) !important;
        border: 1px solid rgba(255,255,255,0.18) !important;
        color: #f8fafc !important;
        border-radius: 10px;
    }
    section[data-testid="stSidebar"] .stButton button {
        background: linear-gradient(120deg, #ec4899, #db2777);
        color: white !important;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        width: 100%;
        transition: transform 0.15s ease;
    }
    section[data-testid="stSidebar"] .stButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 14px -4px rgba(236, 72, 153, 0.6);
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.15);
    }
    .sidebar-title {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        color: #a5b4fc !important;
        margin-top: 14px;
        margin-bottom: 6px;
    }

    /* ── Chat bubbles ──────────────────────────────────────────────────── */
    .stChatMessage {
        border-radius: 16px !important;
        padding: 10px 14px !important;
        margin-bottom: 10px;
        border: 1px solid #eef0f4;
        background: #ffffff !important;
    }
    /* User message bubble */
    .stChatMessage:has(div[data-testid="stChatMessageAvatarUser"]) {
        background: #eef2ff !important;
    }
    /* Assistant message bubble */
    .stChatMessage:has(div[data-testid="stChatMessageAvatarAssistant"]) {
        background: #f0fdf4 !important;
    }
    div[data-testid="stChatMessageContent"],
    div[data-testid="stChatMessageContent"] p,
    div[data-testid="stChatMessageContent"] span,
    div[data-testid="stChatMessageContent"] li {
        font-size: 0.96rem;
        line-height: 1.55;
        color: #1e293b !important;   /* <-- change this hex to change chat text color */
    }

    /* ── File uploader ─────────────────────────────────────────────────── */
    [data-testid="stFileUploaderDropzone"] {
        background: white;
        border: 2px dashed #c7d2fe;
        border-radius: 16px;
    }

    /* ── Metric chips row ─────────────────────────────────────────────── */
    .metric-row {
        display: flex;
        gap: 12px;
        margin-bottom: 16px;
    }
    .metric-chip {
        flex: 1;
        background: white;
        border: 1px solid #eef0f4;
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 2px 8px -4px rgba(15,23,42,0.05);
    }
    .metric-chip .label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: #94a3b8;
        font-weight: 700;
    }
    .metric-chip .value {
        font-size: 1.25rem;
        font-weight: 800;
        color: #1e293b;
        margin-top: 2px;
    }

    /* Chat input bar */
    .stChatInputContainer, [data-testid="stChatInput"] {
        border-radius: 14px !important;
    }
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# HERO HEADER
# ════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="hero">
    <h1>📄 Conversational PDF RAG Chatbot</h1>
    <p>Upload a document, ask anything about it — answers grounded strictly in your file, with full conversation memory.</p>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# SIDEBAR – keys, model options, session management
# ════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    # groq_api_key = st.text_input(
    #     "🔑 Groq API Key",
    #     type="password",
    #     placeholder="gsk_...",
    #     help="Get your free key at https://console.groq.com",
    # )
    groq_api_key = st.secrets["GROQ_API_KEY"]

    st.markdown('<div class="sidebar-title">Model</div>', unsafe_allow_html=True)
    groq_model = st.selectbox(
        "Groq LLM",
        options=[
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
            "mixtral-8x7b-32768",
            "gemma2-9b-it",
        ],
        index=0,
        label_visibility="collapsed",
    )

    embed_model = st.selectbox(
        "Embedding Model",
        options=[
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers/all-mpnet-base-v2",
            "BAAI/bge-small-en-v1.5",
        ],
        index=0,
    )

    st.markdown('<div class="sidebar-title">Chunking</div>', unsafe_allow_html=True)
    chunk_size    = st.slider("Chunk size",    500,  4000, 1500, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0,     500,  150, step=50)

    st.markdown('<div class="sidebar-title">Session</div>', unsafe_allow_html=True)
    session_id = st.text_input("Session ID", value="session_1", label_visibility="collapsed")

    if st.button("🗑️  Clear Chat History"):
        if session_id in st.session_state.get("store", {}):
            st.session_state.store[session_id] = []
        st.success("Chat history cleared!")

    st.markdown("---")
    st.markdown(
        "<small>Built with LangChain 0.3 · Groq · HuggingFace · Streamlit</small>",
        unsafe_allow_html=True,
    )

# ════════════════════════════════════════════════════════════════════════════
# GUARD: API key required
# ════════════════════════════════════════════════════════════════════════════

if not groq_api_key:
    st.markdown("""
    <div class="card">
        <span class="pill pill-amber">⚠️ Setup required</span>
        <p style="margin-top:10px; color:#475569;">
        Enter your <b>Groq API key</b> in the sidebar to get started. It's free at
        <a href="https://console.groq.com" target="_blank">console.groq.com</a>.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Session state init ───────────────────────────────────────────────────────
if "store" not in st.session_state:
    st.session_state.store = {}          # session_id -> list[HumanMessage|AIMessage]

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "last_pdf_name" not in st.session_state:
    st.session_state.last_pdf_name = None

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

# ════════════════════════════════════════════════════════════════════════════
# PDF UPLOAD & INDEXING
# ════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown("#### 📎 Upload document")
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"],
    help="The PDF is chunked and embedded locally — nothing is persisted to disk.",
    label_visibility="collapsed",
)

if uploaded_file is not None:
    if uploaded_file.name != st.session_state.last_pdf_name:
        progress = st.progress(0, text="Reading PDF…")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        loader    = PyPDFLoader(tmp_path)
        documents = loader.load()
        os.unlink(tmp_path)
        progress.progress(30, text="Splitting into chunks…")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        splits = splitter.split_documents(documents)
        progress.progress(60, text="Embedding chunks (first run may take ~30s)…")

        embeddings = HuggingFaceEmbeddings(
            model_name=embed_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
        )
        progress.progress(100, text="Done!")
        time.sleep(0.3)
        progress.empty()

        st.session_state.vectorstore   = vectorstore
        st.session_state.last_pdf_name = uploaded_file.name
        st.session_state.chunk_count   = len(splits)
        st.session_state.store[session_id] = []

        st.markdown(
            f'<span class="pill pill-green">✅ Indexed {len(splits)} chunks from '
            f'{uploaded_file.name}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<span class="pill pill-blue">📌 Using already-indexed: {uploaded_file.name}</span>',
            unsafe_allow_html=True,
        )

st.markdown('</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# BUILD RAG CHAIN  (LCEL — pure langchain-core 0.3 style)
# ════════════════════════════════════════════════════════════════════════════

def build_chain(vectorstore, groq_api_key: str, groq_model: str):
    """
    Returns a callable:  fn(question: str, history: list) -> str
    Uses pure LCEL (no deprecated create_retrieval_chain / RunnableWithMessageHistory).
    """

    llm       = ChatGroq(model=groq_model, groq_api_key=groq_api_key, temperature=0)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # ── Step 1: Rewrite question to be standalone (history-aware) ──────────
    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Given a chat history and the latest user question, "
         "rewrite the question as a standalone question. "
         "Do NOT answer it. Only rewrite if needed, otherwise return as-is."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    def rewrite_question(inputs: dict) -> str:
        """Rewrite the question only when there is history."""
        history = inputs.get("chat_history", [])
        if not history:
            return inputs["question"]
        chain = contextualize_prompt | llm | StrOutputParser()
        return chain.invoke(inputs)

    # ── Step 2: Retrieve context ───────────────────────────────────────────
    def retrieve_context(inputs: dict) -> dict:
        standalone_q = inputs["standalone_question"]
        docs         = retriever.invoke(standalone_q)
        context      = "\n\n".join(d.page_content for d in docs)
        return {**inputs, "context": context}

    # ── Step 3: Answer from context ────────────────────────────────────────
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful AI assistant. "
         "Answer ONLY using the provided context. "
         "If the answer is not in the context, say 'I don't know based on the document.'\n\n"
         "Context:\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    answer_chain = qa_prompt | llm | StrOutputParser()

    # ── Full pipeline ──────────────────────────────────────────────────────
    def run(question: str, chat_history: list) -> str:
        inputs = {"question": question, "chat_history": chat_history}
        standalone = rewrite_question(inputs)
        enriched   = retrieve_context({**inputs, "standalone_question": standalone})
        return answer_chain.invoke(enriched)

    return run

# ════════════════════════════════════════════════════════════════════════════
# CHAT UI
# ════════════════════════════════════════════════════════════════════════════

if st.session_state.vectorstore is None:
    st.markdown("""
    <div class="card" style="text-align:center; padding: 40px 20px;">
        <div style="font-size: 2.4rem;">⬆️</div>
        <p style="color:#64748b; margin-top:6px;">Upload a PDF above to start chatting.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# Helper: get/init history for current session
def get_history() -> list:
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = []
    return st.session_state.store[session_id]

history = get_history()

# ── Metric row ────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="metric-row">
    <div class="metric-chip">
        <div class="label">Document</div>
        <div class="value" style="font-size:0.95rem;">{st.session_state.last_pdf_name}</div>
    </div>
    <div class="metric-chip">
        <div class="label">Chunks indexed</div>
        <div class="value">{st.session_state.chunk_count}</div>
    </div>
    <div class="metric-chip">
        <div class="label">Model</div>
        <div class="value" style="font-size:0.95rem;">{groq_model}</div>
    </div>
    <div class="metric-chip">
        <div class="label">Turns</div>
        <div class="value">{len(history)//2}</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Build chain once (will be rebuilt if model params change — lightweight)
rag_fn = build_chain(
    st.session_state.vectorstore,
    groq_api_key,
    groq_model,
)

# ── Render existing chat history ────────────────────────────────────────────
for msg in history:
    role   = "user"      if isinstance(msg, HumanMessage) else "assistant"
    avatar = "🧑"        if role == "user"                else "🤖"
    with st.chat_message(role, avatar=avatar):
        st.markdown(msg.content)

# ── Chat input ───────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask a question about your PDF…")

if user_input:
    history = get_history()

    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking…"):
            answer = rag_fn(user_input, history)
        st.markdown(answer)

    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=answer))
    st.session_state.store[session_id] = history
    st.rerun()

# ── Chat history expander ────────────────────────────────────────────────────
if history:
    with st.expander(f"📜 Full Chat History ({len(history)//2} turns)", expanded=False):
        for msg in history:
            role  = "You"     if isinstance(msg, HumanMessage) else "Bot"
            color = "#1d4ed8" if role == "You"                 else "#15803d"
            st.markdown(
                f"<span style='color:{color};font-weight:700'>{role}:</span> {msg.content}",
                unsafe_allow_html=True,
            )
