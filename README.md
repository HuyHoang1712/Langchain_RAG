# LangChain RAG Complete Example

This project converts the official LangChain RAG tutorial into a complete runnable Python app.

Official tutorial: https://docs.langchain.com/oss/python/langchain/rag

## What this project teaches

- Load web data into `Document` objects
- Split text into chunks
- Embed chunks
- Store chunks in Chroma vector database
- Retrieve relevant chunks
- Generate an answer using retrieved context
- Print retrieved sources for debugging

## Setup

```bash
python -m venv venv
```

Windows PowerShell:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create `.env` from `.env.example`:

```bash
cp .env.example .env
```

Then edit `.env`:

```env
OPENAI_API_KEY=your_api_key_here
```

## Run

Build the vector database:

```bash
python rag_app.py --build
```

Ask a question:

```bash
python rag_app.py --ask "What is task decomposition?"
```

Rebuild from scratch:

```bash
python rag_app.py --build --reset
```

Change retrieval settings:

```bash
python rag_app.py --ask "What is reflection?" --top-k 6
```

Change chunk settings when rebuilding:

```bash
python rag_app.py --build --reset --chunk-size 800 --chunk-overlap 100
```

## Notes

The app uses a two-step RAG chain:

1. Retrieve documents with vector search.
2. Pass the retrieved context into one LLM call.

This is easier for beginners than agentic RAG, because you can clearly see when retrieval succeeds or fails.
