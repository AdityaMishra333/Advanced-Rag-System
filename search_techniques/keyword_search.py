import json
import numpy as np
import string
from rank_bm25 import BM25Okapi

with open("storage/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

all_words = []
for i in chunks:
    words = []
    for j in i["text"].replace("--", " ").split():
        word = j.strip(string.punctuation).lower()
        if word:
            words.append(word)
    all_words.append(words)

bm25 = BM25Okapi(all_words)

def keyword_search(question):
    
    split_texts = question.split()

    buzzwords = {"who", "what", "how", "where", "when", "why", "which",
        "was", "were", "is", "are", "did", "do", "does",
        "the", "a", "an", "of", "to", "in",
        "his", "her", "he", "she", "it", "given", "really",}

    rare_words = []
    for i in split_texts:
        word = i.strip(string.punctuation).lower()
        if word and word not in buzzwords:
            rare_words.append(word)

    

    scores = bm25.get_scores(rare_words)

    top = []

    for i in np.argsort(scores)[::-1][:20]:
        if scores[i] > 0:
            top.append(i)
    

    return(top)
