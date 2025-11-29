from langchain_huggingface import HuggingFaceEmbeddings
from pprint import pprint  # For better output formatting

# Initialize embeddings model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},  # Use 'cuda' if you have GPU
    encode_kwargs={'normalize_embeddings': True}  # Optional normalization
)

documents = [
    "India is a country that has 29 states",
    "The capital of India is New Delhi",
    "The independence day of India is celebrated on 15 August"
]

# Generate embeddings
vectors = embeddings.embed_documents(documents)

# Print the first vector's first 5 dimensions for demonstration
print(f"Number of documents: {len(vectors)}")
print(f"Embedding dimensions: {len(vectors[0])}")
print("\nSample of first vector (first 5 dimensions):")
pprint(vectors[0][:5])
pprint(str(vectors))

# from langchain_huggingface import HuggingFaceEmbeddings

# embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

# document = [
#     "India is a country that has 29 states",
#     "The capital of India is New Delhi",
#     "The independence day of india is celebrated on 15 August"
# ]

# vector = embeddings.embed_documents(document)

# print(str(vector))