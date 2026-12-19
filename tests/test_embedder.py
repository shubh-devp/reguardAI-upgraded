from src.retrieval.hybrid_retriever import build_embeddings


def test_embedder_returns_384_numbers():
    # fails loudly if the tokenizers version breaks the ONNX embedder again
    vector = build_embeddings().embed_query("penal charges")
    assert len(vector) == 384
