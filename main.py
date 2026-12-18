"""RAG document assistant CLI.

Examples:
    python main.py --question "What is overfitting?"
    python main.py --evaluate
    python main.py            # interactive
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag import RAGAssistant, evaluate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", type=str)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    assistant = RAGAssistant.from_directory(Path(__file__).parent / "data")
    print(f"Indexed {len(assistant.retriever.chunks)} chunks.")

    if args.evaluate:
        print("Retrieval evaluation:", json.dumps(evaluate(assistant)))
        return
    if args.question:
        result = assistant.ask(args.question)
        print(f"\nAnswer: {result['answer']}")
        print(f"Citations: {result['citations']}  Confidence: {result['confidence']}")
        return

    print("Ask a question about ML, deep learning, LLMs, RAG, agents or careers.")
    print("Type 'quit' to exit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if question:
            result = assistant.ask(question)
            print(f"Assistant: {result['answer']}\n")


if __name__ == "__main__":
    main()
