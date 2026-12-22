"""Validate the mapping between FAISS positions and document metadata."""


def validate_alignment(index, documents):
    if index.d != 384 or index.ntotal != len(documents):
        raise ValueError("Expected 384-dimensional vectors and one document per vector")
    for position in range(index.ntotal):
        doc = documents.get(str(position))
        if not isinstance(doc, dict) or not isinstance(doc.get("text"), str):
            raise ValueError(f"Missing document text at position {position}")
