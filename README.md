# LangChain Docs RAG Agent

A chat assistant that answers questions about the official LangChain documentation, in Spanish, and cites the file and page behind each fact. If the answer is not in the documents, it is instructed to say so instead of guessing.

Built with LangChain, Gemini and Streamlit. It runs on the Gemini API free tier.

## Features

- **Agentic retrieval:** the agent decides when to search, writes its own query, and can search again if the results are not enough. A greeting does not trigger a search.
- **Cross-language search:** you ask in Spanish and it finds answers in English documents, because embeddings compare meaning rather than words.
- **Page-level citations:** each chunk keeps its source file and page number.
- **Visible evidence:** the web app shows the chunks retrieved for each answer, so you can check the citations yourself.
- **Conversation memory:** follow-up questions such as "can you give me an example of that?" work.
- **Saved index:** embeddings are computed once and stored on disk, not on every run.

## How it works

```text
INDEXING (once)
PDFs -> pages with metadata -> chunks -> Gemini embeddings -> vector_store.json

ASKING (every question)
Question -> agent -> buscar_documentacion tool -> top 8 chunks -> cited answer
```

| File | Role |
|---|---|
| `file_reader.py` | Reads the PDFs and returns one `Document` per page |
| `indexing.py` | Splits pages into chunks, embeds them and saves the index |
| `tools.py` | Exposes semantic search as a tool for the agent |
| `agent.py` | Defines the model, the system prompt and the memory |
| `app.py` | Streamlit web chat |
| `chat.py` | Terminal chat |
| `rag.py`, `buscar.py`, `check.py` | Small scripts from earlier steps, useful to study each part on its own |

## Tech stack

Python 3.12 · LangChain · LangGraph (memory) · Gemini (`gemini-3.5-flash-lite`, `gemini-embedding-001`) · Streamlit · pypdf · uv

## Getting started

You need [uv](https://docs.astral.sh/uv/) and a Gemini API key from [Google AI Studio](https://aistudio.google.com/).

```bash
git clone https://github.com/NicolasPazos123/rag-docs.git
cd rag-docs
uv sync
```

Create a `.env` file:

```env
GOOGLE_API_KEY=your_api_key_here
```

Build the index once, then start the app:

```bash
uv run python indexing.py
uv run streamlit run app.py
```

To use your own documents, put the PDFs in `pdfs/`, run `indexing.py` again, and update the prompt in `agent.py` and the tool description in `tools.py`. On the free tier, Google may use the data you send to improve its products, so do not index private documents.

## What I learned

- **Retrieval quality matters as much as the model.** With 4 chunks, one test answer was confusing and its citation incomplete, because the clearest passage ranked fifth. Raising it to 8 and tightening the prompt fixed that answer with the same model.
- **Vector search always returns something.** An unrelated question still gets its closest chunks, so the prompt has to tell the model when to say "not in the documents".
- **More context costs more.** In one test, reading the 8 retrieved chunks took about 1,900 input tokens, against about 200 to decide what to search.

## Limitations

- The index covers two documentation pages: tools and short-term memory.
- Conversation memory lives in RAM and is lost when the app stops.
- Quality was checked by hand on a few questions; there is no automated evaluation yet.
- Scanned PDFs are not supported, since there is no OCR.

## Credits

Based on the [RAG_LangChain](https://github.com/Mohamad-Hachem/RAG_LangChain) tutorial by Mohamad Hachem, adapted to Gemini with page-level citations, a saved index, conversation memory and visible sources.

The PDFs contain the Python content of the [official LangChain documentation](https://docs.langchain.com), reformatted. MIT License, Copyright (c) LangChain. See `pdfs/LICENSE-langchain.txt`.
