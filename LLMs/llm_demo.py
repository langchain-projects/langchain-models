from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv() #loading our .env file variable to our code

llm = OpenAI(model='gpt-3.5-turbo-instruct')

result = llm.invoke("Tell me something out Donald Trumph")

print(result)