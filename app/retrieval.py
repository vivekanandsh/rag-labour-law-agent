"""Embeddings and FAISS."""
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def embeddings(model_name):
    kwargs = {"model_name": model_name, "encode_kwargs": {"normalize_embeddings": True}}
    model = HuggingFaceEmbeddings(**kwargs)
    if "bge" in model_name.lower():
        # BGE is tuned for an instruction on queries only, not on documents
        prefix = "Represent this sentence for searching relevant passages: "

        class Bge(HuggingFaceEmbeddings):
            def embed_query(self, text):
                return super().embed_query(prefix + text)

        model = Bge(**kwargs)
    return model


def build_store(chunks, model):
    return FAISS.from_documents(
        [Document(page_content=c["text"], metadata={k: v for k, v in c.items() if k != "text"})
         for c in chunks], model)


def searcher(store):
    def search(query, k):
        return [{"text": d.page_content, **d.metadata} for d in store.similarity_search(query, k=k)]
    return search
