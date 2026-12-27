import json
import re
import numpy as np
import string

with open("storage/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

def keyword_search(question):
    
    split_texts = question.split()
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

    

    scores = []

    for i in chunks:
        score = 0
        for j in i["text"].replace("--", " ").split():
            word = j.strip(string.punctuation).lower()
            if word in rare_words:
                score += 1
        scores.append(score)

    top = np.argsort(scores)[::-1][:5]
    

    return(top)
