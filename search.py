from sentence_transformers import SentenceTransformer
import numpy as np
import json

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

system_prompt = """Answer only from the context given below.
Do not use your own knowledge.
If the answer is not in the context, reply only: "Nothing found."
Keep the answer short and mention the story name."""

with open("storage/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

vectors = np.load("storage/vectors.npy")

ques = "Who is Irene Adler?"
ques_vector = model.encode(ques)

scores =  vectors @ ques_vector
top = np.argsort(scores)[::-1][:5]

context = ""

for i in top:
    context = context + chunks[i]["group"] + "\n" + chunks[i]["text"] + "\n\n"

message = "context : " + context + "question : " + ques
print(message)
