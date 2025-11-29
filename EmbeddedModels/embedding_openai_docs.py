from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=32)
documents = [
    "India is a country that has 29 states",
    "The capital of India is New Delhi",
    "The independence day of india is celebrated on 15 August"
]

vector = embedding.embed_documents(documents)
print(str(vector))

