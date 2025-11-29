from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model="text-embedding-3-large",
                 dimensions=32)

vector = embedding.embed_query("India is a country that has 29 states")

print(str(vector))