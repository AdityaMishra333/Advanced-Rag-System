import json
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

with open("storage/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

vectors = np.load("storage/vectors.npy")

with open("evals.json", "r", encoding="utf-8") as f:
    ques = json.load(f)

hits = 0

for i in ques:

    ques_vector = model.encode(i["question"])

    scores =  vectors @ ques_vector
    top = np.argsort(scores)[::-1][:5]

    found = False

    for f in top:
        if i["evidence"] in chunks[f]["text"]:
            found = True

    if found:
        hits += 1

    print(i["question"], found)

print("total hits : ", hits)
