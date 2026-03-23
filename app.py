import os
import streamlit as st
from rag_pipeline import load_and_index_pdfs, get_retriever, build_rag_chain

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📄",
    layout="wide"
)

# ── Title ─────────────────────────────────────────────────────
st.title("📄 PDF RAG Assistant")
st.markdown("Ask questions about your PDF documents using AI.")
st.divider()

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    docs_folder = st.text_input(
        "PDF Folder Path",
        value="docs",
        help="Folder where your PDF files are stored"
    )

    load_btn = st.button("🔄 Load & Index PDFs", use_container_width=True)

    st.divider()
    st.markdown("### How to use")
    st.markdown("""
    1. Put your PDF files in the `docs` folder
    2. Click **Load & Index PDFs**
    3. Type your question in the chat
    4. Press **Enter** to ask
    """)

# ── Session state ─────────────────────────────────────────────
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ── Load PDFs ─────────────────────────────────────────────────
if load_btn:
    if not os.path.exists(docs_folder):
        st.sidebar.error(f"Folder '{docs_folder}' not found.")
    else:
        with st.spinner("Loading and indexing PDFs... please wait ⏳"):
            try:
                # Step 1: Load PDFs and build vectorstore
                vectorstore = load_and_index_pdfs(docs_folder)

                # Step 2: Create retriever from vectorstore
                retriever = get_retriever(vectorstore)

                # Step 3: Build rag_chain using retriever
                rag_chain = build_rag_chain(retriever)

                # Step 4: Store separately in session state
                st.session_state.retriever = retriever
                st.session_state.rag_chain = rag_chain

                pdf_count = len([f for f in os.listdir(docs_folder) if f.endswith(".pdf")])
                st.sidebar.success(f"✅ {pdf_count} PDF(s) indexed successfully!")
                st.session_state.chat_history = []  # reset chat on reload

            except FileNotFoundError as e:
                st.sidebar.error(str(e))
            except Exception as e:
                st.sidebar.error(f"Error: {str(e)}")

# ── Chat area ─────────────────────────────────────────────────
if st.session_state.rag_chain is None:
    st.info("👈 Please load your PDFs from the sidebar to get started.")
else:
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    user_question = st.chat_input("Ask a question about your PDF...")

    if user_question:
        # Show user message
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })
        with st.chat_message("user"):
            st.markdown(user_question)

        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Invoke rag_chain directly (it's a Runnable, not a tuple)
                    answer = st.session_state.rag_chain.invoke(user_question)
                    st.markdown(answer)

                    # Show source chunks
                    source_docs = st.session_state.retriever.invoke(user_question)
                    if source_docs:
                        with st.expander("📚 Source Chunks Used"):
                            for i, doc in enumerate(source_docs, 1):
                                st.markdown(f"**Chunk {i}** — Page {doc.metadata.get('page', 'N/A')}")
                                st.caption(doc.page_content[:300] + "...")
                                st.divider()

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Error getting response: {str(e)}")
