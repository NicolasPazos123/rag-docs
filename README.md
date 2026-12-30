# RAG Agent for Your Documents

A chat assistant that answers questions about PDF documents, in Spanish, and cites the file and page behind each fact. It opens with part of the official LangChain documentation loaded, and you can upload your own PDFs. If the answer is not in the documents, it is instructed to say so instead of guessing.

![The app answering a question and citing the file and page](docs/captura.png)

Built with LangChain, Gemini and Streamlit. It runs on the Gemini API free tier.

## Features

- **Upload your own PDFs:** each browser session gets its own index and its own agent, so documents are not mixed between users.
- **Agentic retrieval:** the agent decides when to search, writes its own query, and can search again if the results are not enough. A greeting does not trigger a search.
- **Cross-language search:** you ask in Spanish and it finds answers in English documents, because embeddings compare meaning rather than words.
- **Page-level citations:** each chunk keeps its source file and page number.
- **Visible evidence:** the web app shows the chunks retrieved for each answer, so you can check the citations yourself.
- **Conversation memory:** follow-up questions such as "can you give me an example of that?" work.
- **Saved index:** embeddings for the sample documents are computed once and stored on disk, not on every run.

Every answer can be checked against the chunks the agent retrieved:

![Expanded list of retrieved chunks with their file and page](docs/fragmentos.png)

## How it works

```text
INDEXING
PDFs -> pages with metadata -> chunks -> Gemini embeddings -> vector store
(sample docs are saved to vector_store.json; uploads stay in memory)

ASKING (every question)
Question -> agent -> buscar_documentos tool -> top 8 chunks -> cited answer
```

| File | Role |
|---|---|
| `file_reader.py` | Reads the PDFs and returns one `Document` per page |
| `indexing.py` | Splits pages into chunks and creates the vector store; run it to save the sample index |
| `tools.py` | Creates a search tool for a given vector store |
| `agent.py` | Creates an agent with its model, system prompt and memory |
| `app.py` | Streamlit web chat and PDF upload |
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

To use your own documents, upload them in the sidebar and click **Procesar**. On the free tier, Google may use the data you send to improve its products, so do not upload private documents.

## What I learned

- **Retrieval quality matters as much as the model.** With 4 chunks, one test answer was confusing and its citation incomplete, because the clearest passage ranked fifth. Raising it to 8 and tightening the prompt fixed that answer with the same model.
- **Vector search always returns something.** An unrelated question still gets its closest chunks, so the prompt has to tell the model when to say "not in the documents".
- **More context costs more.** In one test, reading the 8 retrieved chunks took about 1,900 input tokens, against about 200 to decide what to search.

## Limitations

- The sample index covers two documentation pages: tools and short-term memory.
- Uploads are limited to 100 chunks in total, to stay within the free tier.
- Conversations and uploaded documents live in RAM and are lost when you reload the page or stop the app.
- Quality was checked by hand on a few questions; there is no automated evaluation yet.
- Scanned PDFs are not supported, since there is no OCR.

## Credits

Based on the [RAG_LangChain](https://github.com/Mohamad-Hachem/RAG_LangChain) tutorial by Mohamad Hachem, adapted to Gemini with page-level citations, a saved index, conversation memory and visible sources.

The PDFs contain the Python content of the [official LangChain documentation](https://docs.langchain.com), reformatted. MIT License, Copyright (c) LangChain. See `pdfs/LICENSE-langchain.txt`.
