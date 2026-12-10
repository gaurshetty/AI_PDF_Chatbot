"""PDF RAG chatbot: Streamlit + LangChain + OpenAI."""
import hashlib
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="wide")

# ---------- Prompts ----------
CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and the latest user question, rewrite the question "
     "as a standalone question that can be understood without the history. "
     "Do NOT answer it. If it is already standalone, return it unchanged."),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant that answers questions using ONLY the context "
     "extracted from the user's PDF documents.\n"
     "- If the answer is not in the context, say: \"I couldn't find that in the "
     "uploaded documents.\" Do not make things up.\n"
     "- Be concise and accurate. Use bullet points when listing things.\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])


# ---------- Helpers ----------
def files_signature(files) -> str:
    h = hashlib.md5()
    for f in files:
        h.update(f.name.encode())
        h.update(f.getvalue())
    return h.hexdigest()


def build_vector_store(files, api_key: str, chunk_size: int, chunk_overlap: int):
    docs = []
    for f in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(f.getvalue())
            path = tmp.name
        try:
            pages = PyPDFLoader(path).load()
            for p in pages:
                p.metadata["source"] = f.name
                p.metadata["page"] = int(p.metadata.get("page", 0)) + 1
            docs.extend(pages)
        finally:
            os.remove(path)

    docs = [d for d in docs if d.page_content.strip()]
    if not docs:
        raise ValueError(
            "No extractable text found. The PDFs may be scanned images (OCR needed)."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    return FAISS.from_documents(chunks, embeddings), len(chunks)


def to_lc_history(messages):
    out = []
    for m in messages:
        cls = HumanMessage if m["role"] == "user" else AIMessage
        out.append(cls(content=m["content"]))
    return out


# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input(
        "OpenAI API key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
    )
    model = st.selectbox("Chat model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"])
    top_k = st.slider("Chunks to retrieve (k)", 2, 10, 4)
    chunk_size = st.slider("Chunk size", 500, 2000, 1000, step=100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 200, step=50)

    st.header("📄 Documents")
    uploaded = st.file_uploader(
        "Upload PDF files", type=["pdf"], accept_multiple_files=True
    )
    process = st.button("Process documents", type="primary", use_container_width=True)

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- State ----------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("vs", None)
st.session_state.setdefault("sig", None)

# ---------- Indexing ----------
if process:
    if not api_key:
        st.sidebar.error("Please enter your OpenAI API key.")
    elif not uploaded:
        st.sidebar.error("Please upload at least one PDF.")
    else:
        sig = files_signature(uploaded) + f"{chunk_size}-{chunk_overlap}"
        if sig == st.session_state.sig:
            st.sidebar.info("These documents are already processed.")
        else:
            with st.spinner("Reading, chunking and embedding PDFs..."):
                try:
                    vs, n = build_vector_store(uploaded, api_key, chunk_size, chunk_overlap)
                    st.session_state.vs = vs
                    st.session_state.sig = sig
                    st.session_state.messages = []
                    st.sidebar.success(f"Indexed {len(uploaded)} file(s) → {n} chunks")
                except Exception as e:
                    st.sidebar.error(f"Failed to process PDFs: {e}")

# ---------- Chat UI ----------
st.title("📄 Chat with your PDFs")

if st.session_state.vs is None:
    st.info("Upload one or more PDFs in the sidebar and click **Process documents** to begin.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(f"**{s['source']}** · page {s['page']}")
                    st.caption(s["snippet"])

question = st.chat_input(
    "Ask a question about your documents...",
    disabled=st.session_state.vs is None,
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            llm = ChatOpenAI(model=model, temperature=0, api_key=api_key, streaming=True)
            history = to_lc_history(st.session_state.messages[:-1])

            # 1) Make the follow-up question standalone for better retrieval
            standalone = question
            if history:
                standalone = (CONDENSE_PROMPT | llm | StrOutputParser()).invoke(
                    {"chat_history": history[-6:], "question": question}
                )

            # 2) Retrieve relevant chunks
            retrieved = st.session_state.vs.similarity_search(standalone, k=top_k)
            context = "\n\n".join(
                f"[{d.metadata['source']} - p.{d.metadata['page']}]\n{d.page_content}"
                for d in retrieved
            )

            # 3) Generate the grounded answer (streamed)
            chain = ANSWER_PROMPT | llm | StrOutputParser()
            answer = st.write_stream(
                chain.stream(
                    {
                        "context": context,
                        "chat_history": history[-6:],
                        "question": question,
                    }
                )
            )

            sources = [
                {
                    "source": d.metadata["source"],
                    "page": d.metadata["page"],
                    "snippet": d.page_content[:300].replace("\n", " ") + "...",
                }
                for d in retrieved
            ]
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"**{s['source']}** · page {s['page']}")
                    st.caption(s["snippet"])

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as e:
            st.error(f"Something went wrong: {e}")
