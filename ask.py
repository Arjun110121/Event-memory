"""Ask one question from the terminal:   python ask.py "What is our advance policy for new vendors?"
Or run with no question to get an interactive prompt (type 'exit' to quit)."""

import sys

from dotenv import load_dotenv

from memory import Assistant, render

load_dotenv()  # reads LLM_API_KEY etc. from the .env file


def main():
    assistant = Assistant()
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else None
    while True:
        question = questions.pop() if questions else input("\nAsk> ").strip()
        if question.lower() in ("", "exit", "quit"):
            break
        print("\n" + render(question, assistant.ask(question), assistant.docs))
        if len(sys.argv) > 1:
            break


if __name__ == "__main__":
    main()
