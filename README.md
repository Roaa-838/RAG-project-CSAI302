# Text retrieval with persistent corrections

A Streamlit question-answering application retrieves passages from a Simple English Wikipedia subset and lets users add corrections to a working index. This changes future retrieval while keeping model weights fixed.

## Architecture and contributions

The team’s [index builder](src/embedding_vectorDB.py) normalizes 384-dimensional MiniLM embeddings for exact inner-product search with FAISS. Roaa integrated the index with the [Groq backend](rag_backend.py) and implemented persistent corrections. Teammates developed the original index builder and interface.

## Local use

Run in a clean working directory with a trusted index. Make a writable copy for feedback. The following copy command expects `local-store` to be absent.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -c "import shutil; shutil.copytree('embeddings', 'local-store')"
python -m streamlit run app.py
```

Before launching Streamlit, copy [.env.example](.env.example) to `.env` and set `GROQ_API_KEY` and `RAG_STORE=local-store`. The app needs the `all-MiniLM-L6-v2` model. Queries and retrieved passages reach an external provider. Use only permitted text.

## Reproducibility

The [tests](tests/test_store.py) check index dimensions, vector count and document IDs without contacting the model provider. Keep the FAISS file and `doc_store.json` from the same build. The builder overwrites its destination, so use a disposable copy when rebuilding. For raw corpus preparation, install the NLTK `punkt_tab` resource and supply `dataset/AllCombined.txt`.

Feedback is unmoderated. Use a single writer and back up both files together. The two writes are separate and a failure can leave them out of sync. Check source-text licensing before redistributing derived files.

## Attribution

No code license is specified. Contact the authors before reuse. External datasets, model weights and third-party software retain their own terms.
