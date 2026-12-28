from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
vectors = np.load("storage/vectors.npy")

def vector_search(question):
    ques_vector = model.encode(question)
    scores = vectors @ ques_vector
    top = np.argsort(scores)[::-1][:20]
    return top