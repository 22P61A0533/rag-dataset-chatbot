
import os
from dotenv import load_dotenv
from groq import Groq


# Step 1: Load environment variables
load_dotenv()

# Step 2: Get the API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")


# Step 3: Connect to Groq
client = Groq(api_key=api_key)


# Step 4: Send a test question to the LLM
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": "Explain what a college FAQ chatbot does in two sentences."
        }
    ]
)


# Step 5: Display the answer
print("\nLLM Response:")
print(response.choices[0].message.content)
