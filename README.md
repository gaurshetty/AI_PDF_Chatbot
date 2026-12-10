# PDF RAG Chatbot

Upload PDFs and ask questions; answers are grounded in the documents (with page-level sources).

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your OPENAI_API_KEY (or paste it in the sidebar)
streamlit run app.py
```

## How it works
PDF → PyPDFLoader → RecursiveCharacterTextSplitter → OpenAI embeddings → FAISS (in-memory)
→ question rewritten using chat history → top-k retrieval → GPT answers using only retrieved context.
