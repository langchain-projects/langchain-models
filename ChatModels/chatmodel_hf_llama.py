from langchain_huggingface import HuggingFaceEndpoint
from langchain_huggingface.chat_models import ChatHuggingFace  # Updated import
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Verify the API key is loaded
if "HUGGINGFACEHUB_API_TOKEN" not in os.environ:
    raise ValueError("Please set HUGGINGFACEHUB_API_TOKEN in your environment")

# Initialize the LLM - Note: TinyLlama might not work with endpoint
# Using a more reliably supported model
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.1",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.7,
    top_p=0.95
)

# Create chat model using the updated import
chat_model = ChatHuggingFace(llm=llm)

# Create chat messages
messages = [HumanMessage(content="Tell me something about India.")]

# Get response
response = chat_model.invoke(messages)
print(response.content)