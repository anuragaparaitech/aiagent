import sys
sys.path.append(".")
from app.rag import answer

history = []
print("Chat with the bot (type 'exit' to quit)")
while True:
    q = input("\nYou: ")
    if q.strip().lower() == "exit":
        break
    try:
        result = answer(q, history)
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        continue
    print("Bot:", result["answer"])
    print("Sources:", result["sources"])
    history += [
        {"role": "user", "content": q},
        {"role": "assistant", "content": result["answer"]},
    ]