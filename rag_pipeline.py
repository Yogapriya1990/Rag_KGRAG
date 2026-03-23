import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()


def load_and_index_pdfs(docs_folder: str):
    """Load all PDFs from a folder and build a FAISS vector store."""
    all_docs = []

    pdf_files = [f for f in os.listdir(docs_folder) if f.endswith(".pdf")]

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in '{docs_folder}' folder.")

    for pdf_file in pdf_files:
        pdf_path = os.path.join(docs_folder, pdf_file)
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(all_docs)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore


def format_docs(docs):
    """Combine retrieved document chunks into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


def get_retriever(vectorstore):
    """Return retriever from vectorstore."""
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )


def build_rag_chain(retriever):
    """Build and return ONLY the RAG chain (no tuple)."""

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant. Answer the question using only the context provided below.
If the answer is not found in the context, say "I couldn't find the answer in the provided documents."

<context>
{context}
</context>

Question: {question}

Answer:
""")

    # Pure LCEL chain â€” no langchain.chains import needed
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain
