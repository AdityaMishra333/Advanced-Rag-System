from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

vectors = model.encode(["The king was angry", "The ruler was furious", "I like mangoes"])

print(vectors.shape)
print(model.similarity(vectors[0], vectors[1]))
print(model.similarity(vectors[0], vectors[2]))