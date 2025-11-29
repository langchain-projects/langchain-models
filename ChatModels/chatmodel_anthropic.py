from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

# I don't have API keys for anthropic claude so cannot make call to LLM model.  
model = ChatAnthropic(model="claude-3-3-sonnet")

result = model.invoke("What is the topmost programming language")

print(result)