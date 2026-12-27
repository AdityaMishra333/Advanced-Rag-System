import json
import re
import numpy as np
import string
# from rank_bm25 import BM25Okapi

with open("evals.json", "r", encoding="utf-8") as f:
    ques = json.load(f)

text = ques[0]["question"]
print(text)

split_texts = text.split()
print(split_texts)

buzzwords = {"who", "what", "how", "where", "when", "why", "which",
    "was", "were", "is", "are", "did", "do", "does",
    "the", "a", "an", "of", "to", "in",
    "his", "her", "he", "she", "it", "given", "really",}

rare_words = []
for i in split_texts:
    word = i.strip(string.punctuation).lower()
    if word and word not in buzzwords:
        rare_words.append(word)

print(rare_words)