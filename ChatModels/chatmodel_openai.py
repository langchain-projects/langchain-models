from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model='gpt-4', temperature=1.9, max_completion_tokens=1000)

result = model.invoke("Tell me something about Donald Trumph")

print(result.content)