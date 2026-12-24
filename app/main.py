"""Interactive CLI."""
from app.agent import RAGAgent


def main():
    print("Labour Law RAG Agent (India). Type 'exit' to stop. Information only, not legal advice.")
    agent = RAGAgent()
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in ("exit", "quit", "q"):
            break
        if not question:
            continue
        result = agent.query(question)
        print(f"\n{result['answer']}\n")
        for s in result["sources"]:
            print(f"  - {s['source']}: {s['section'] or 'page ' + str(s['page'])}")
        print(f"Search scores: {result['search_scores']}")
        print(f"Answer scores: {result['answer_scores']}")


if __name__ == "__main__":
    main()
