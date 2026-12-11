
import os
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Loading the sentence transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Reading text files from the documents folder
documents = []

folder = "documents"

for file in os.listdir(folder):
    if file.endswith(".txt"):
        path = os.path.join(folder, file)

        with open(path, "r", encoding="utf-8") as f:
            data = f.read()
            documents.append(data)

print("Documents loaded:", len(documents))


# Splitting the text into small parts
chunks = []

for doc in documents:
    start = 0

    while start < len(doc):
        part = doc[start:start + 300]
        chunks.append(part)
        start = start + 250

print("Total chunks:", len(chunks))


# Converting text chunks into embeddings
embeddings = model.encode(chunks)

print("Text converted into embeddings!")


# Searching for an answer
def search_answer(question):

    question_vector = model.encode([question])

    similarity = cosine_similarity(
        question_vector, embeddings
    )

    index = similarity[0].argmax()

    return chunks[index]


# Asking questions from the documents
while True:

    question = input("\nAsk your question (type exit to stop): ")

    if question.lower() == "exit":
        print("Thank you!")
        break

    answer = search_answer(question)

    print("\nAnswer:")
    print(answer)
