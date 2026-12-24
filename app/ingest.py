"""Build the vector store.  Usage: python -m app.ingest [strategy]"""
import sys

import yaml
from langchain.schema import Document

from app.corpus import chunk, load_documents
from app.retrieval import build_store, embeddings


def make_chunks(docs, strategy, settings):
    size, overlap = settings["chunk_size"], settings["chunk_overlap"]
    if strategy in ("section", "fixed"):
        return chunk(docs, strategy, size, overlap)
    from app.chunking_strategies import AdvancedChunkingStrategies as S
    splitters = {"recursive": lambda: S.recursive_chunking(size, overlap),
                 "semantic": lambda: S.semantic_chunking(size, overlap),
                 "token_based": lambda: S.token_based_with_overlap(512, 128),
                 "agentic": lambda: S.agentic_chunking(max_chunk_size=1500, overlap=200)}
    pages = [Document(page_content=d["text"], metadata={"source": d["source"], "page": d["page"]})
             for d in docs]
    return [{"text": c.page_content, **c.metadata}
            for c in splitters[strategy]().split_documents(pages)]


def run(strategy=None, config_path="config.yaml"):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    strategy = strategy or config["chunking"]["strategy"]
    docs = load_documents()
    chunks = make_chunks(docs, strategy, config["chunking"])
    build_store(chunks, embeddings(config["embeddings"]["model_name"])).save_local(
        config["vectordb"]["persist_directory"])
    print(f"Indexed {len(chunks)} chunks from {len(docs)} documents ({strategy}).")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
