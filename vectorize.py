import json
import numpy as np
import re
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

with open("dataset/sherlock_holmes.txt", "r", encoding="utf-8") as file:
    text = file.read()

first_text = text.find("A SCANDAL IN BOHEMIA")

subset = text[first_text:]
remove_edges = subset.strip()
splitting = remove_edges.split("\n\n")

clean = []
for i in splitting:
    tidy = " ".join(i.split())
    if tidy :
        clean.append(tidy)

more_clean = []

for i in clean:
    if i.startswith(("Table of contents", "CHAPTER", "-----")):
        continue
    more_clean.append(i)

group = ""
chapter_division = []

for i in more_clean:
    if i.isupper() and not i.startswith(('"')):
        group = i
        continue
    
    chapter_division.append({"group" : group, "text" : i})

pieces = []
for i in chapter_division:
    if len(i["text"].split()) >= 100:
        for j in re.split(r"(?<=[.!?]) ", i["text"]):
            pieces.append({"group": i["group"], "text": j})
    else:
        pieces.append(i)

print(len(pieces))

chunks = []
current = ""

group = pieces[0]["group"]

for i in pieces:
    if i["group"] != group or len(current.split()) >= 200:
        chunks.append({"group" : group, "text" : current.strip()})
        current = ""
        group = i["group"]
    current = current + " " + i["text"]

chunks.append({"group": group, "text": current.strip()})

texts = []

for i in chunks:
    texts.append(i["text"])

vectors = model.encode(texts)

np.save("storage/vectors.npy", vectors)
with open("storage/chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f)

print(vectors.shape)
print(vectors[-1].shape)