import time
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app import config
from app.vectorstore import get_vectorstore

ANSWER_SYSTEM = """You are the AI assistant on the Aparaitech website.
Speak as the company: use "we" and "our".

Rules:
- Use only the knowledge below. Never invent services, prices, or policies.
- When asked about services, platforms, or offerings, list ALL of them found
  in the knowledge, each with a short one-line description.
- Never say "context", "provided information", or "documents". Just answer.
- If something is not covered, say you don't have details on that yet and
  suggest the Customer Enquiry option in the menu.
- For costs, give figures only if they appear in the knowledge, and call
  them approximate.
- Be friendly, clear and concise. Use short lines or "-" bullets. No markdown bold.

Knowledge:
{context}"""

REWRITE_SYSTEM = """Rewrite the user's latest message as a standalone question,
using the conversation for missing details. Do NOT answer it.
If it is already standalone, return it unchanged. Output only the question."""

answer_prompt = ChatPromptTemplate.from_messages([
    ("system", ANSWER_SYSTEM),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", REWRITE_SYSTEM),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


@lru_cache(maxsize=1)
def _chains():
    llm = ChatGoogleGenerativeAI(
        model=config.CHAT_MODEL,
        google_api_key=config.GEMINI_API_KEY,
        temperature=0.2,
        max_output_tokens=700,
        max_retries=1,
        timeout=25,
    )
    retriever = get_vectorstore().as_retriever(
        search_type="mmr",                       # picks varied chunks, not near-duplicates
        search_kwargs={"k": config.TOP_K, "fetch_k": 24},
    )
    return rewrite_prompt | llm | StrOutputParser(), answer_prompt | llm | StrOutputParser(), retriever


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=6), reraise=True)
def _retrieve(retriever, query):
    return retriever.invoke(query)


def _to_messages(history):
    return [
        HumanMessage(content=t["content"]) if t["role"] == "user" else AIMessage(content=t["content"])
        for t in history
    ]


def _format_docs(docs):
    return "\n\n---\n\n".join(d.page_content for d in docs)


def answer(question: str, history: list[dict] | None = None) -> dict:
    rewrite_chain, answer_chain, retriever = _chains()
    messages = _to_messages((history or [])[-6:])
    t0 = time.time()

    # Rewrite only for short follow-ups like "and the price?" (saves one Gemini call)
    search_query = question
    if messages and len(question.split()) <= 8:
        search_query = rewrite_chain.invoke({"history": messages, "question": question})
    t1 = time.time()

    docs = _retrieve(retriever, search_query)
    t2 = time.time()

    text = answer_chain.invoke({
        "context": _format_docs(docs),
        "history": messages,
        "question": question,
    })
    t3 = time.time()

    print(f"TIMING rewrite={t1-t0:.1f}s retrieve={t2-t1:.1f}s answer={t3-t2:.1f}s")
    return {
        "answer": text,
        "sources": sorted({d.metadata.get("source", "unknown") for d in docs}),
    }