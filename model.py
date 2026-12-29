import json
from dotenv import load_dotenv
from smolagents import OpenAIServerModel
import os
from search_techniques.hybrid_search import hybrid_search

load_dotenv()

llm = OpenAIServerModel(
    model_id="qwen/qwen3.8-27b",
    api_base="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
    max_tokens=300,
    reasoning_effort="none",
)

system_prompt = """Answer only from the context given below.
Do not use your own knowledge.
If the answer is not in the context, reply only: "Nothing found."
Keep the answer short and mention the story name."""

print("Advanced RAG System \n")

with open("storage/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

while(1):
    ques = input("\n Ask a question (or type exit) : ")

    if ques.lower() == "exit":
        break

    top = hybrid_search(ques)[:5]

    context = ""

    for i in top:
        context = context + chunks[i]["group"] + "\n" + chunks[i]["text"] + "\n\n"

    message = "context : " + context + "question : " + ques

    result = llm.generate([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": message},
    ])

    print("Answer:", result.content)