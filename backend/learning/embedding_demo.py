from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

sentence1 = "Kubernetes Pod keeps restarting."

sentence2 = "CrashLoopBackOff occurred."

sentence3 = "I bought a new iPhone."

embedding1 = model.encode(sentence1)

embedding2 = model.encode(sentence2)

embedding3 = model.encode(sentence3)

print(
    cosine_similarity(
        [embedding1],
        [embedding2]
    )
)

print(
    cosine_similarity(
        [embedding1],
        [embedding3]
    )
)