"""Labour law RAG agent."""
import yaml
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI

from app.graph import build_graph
from app.pipeline import Pipeline
from app.retrieval import embeddings, searcher

load_dotenv()


class RAGAgent:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.vectorstore = FAISS.load_local(
            self.config["vectordb"]["persist_directory"],
            embeddings(self.config["embeddings"]["model_name"]),
            allow_dangerous_deserialization=True,  # only ever load an index you built yourself
        )
        llm = ChatOpenAI(model=self.config["llm"]["model"],
                         temperature=self.config["llm"]["temperature"])
        self.graph = build_graph(Pipeline(searcher(self.vectorstore),
                                          lambda prompt: llm.invoke(prompt).content, self.config))

    def query(self, question: str) -> dict:
        result = self.graph.invoke({"question": question})
        return {"question": question, "answer": result["answer"], "sources": result.get("sources", []),
                "search_scores": result.get("search_scores", {}),
                "answer_scores": result.get("answer_scores", {})}
