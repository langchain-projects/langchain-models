from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load environment variables
load_dotenv()

# Initialize embeddings
embeddings = OpenAIEmbeddings(model='text-embedding-3-large',
                             dimensions=300)

# Documents - fixed missing commas between strings
documents = [
    "Gautam Gambhir is an ex-Indian player and the current coach of Indian national cricket team",
    "Virat Kohli is the most successful test captain and known for his elegant and classic batting technique",
    "MS Dhoni is the only captain of Indian cricket team who has won two World Cups and Champions Trophy.",
    "Sachin Tendulkar was known as the god of cricket and was the ex-Indian national cricket player",
    "Jasprit Bumrah is a right arm fast bowler and known for his unorthodox bowling style"
]

query = "Tell me about Sachin"

# Generate embeddings
doc_embeddings = embeddings.embed_documents(documents)
query_embeddings = embeddings.embed_query(query)
print("Document Embedding: ", doc_embeddings)
print("Query Embedding: ", query_embeddings)

# Calculate similarities
similarity_scores = cosine_similarity([query_embeddings], doc_embeddings)[0]

# Get the most similar document
index, similarity_score = max(enumerate(similarity_scores), key=lambda x: x[1])

# Print results
print("Query:", query)
print(documents[index])
print(f"\nSimilarity score: {similarity_score:.4f}")