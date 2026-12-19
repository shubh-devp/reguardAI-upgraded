"""Build the retrieval index ahead of time.

Run this before starting the API, so no request ever has to rebuild it (which
would download the model and re-embed the whole corpus):

    python -m src.retrieval.build_index
"""

from src.retrieval.hybrid_retriever import load_chunks_from_json, build_chroma_hybrid_retriever


def main():
    docs = load_chunks_from_json()
    build_chroma_hybrid_retriever(docs, allow_rebuild=True)
    print("Retrieval index is ready.")


if __name__ == "__main__":
    main()
