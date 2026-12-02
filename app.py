
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load API key
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# Create Gemini client
client = genai.Client(api_key=api_key)

# Create conversation history
chat_history = []

print("Welcome to My AI Chatbot!")
print("Type 'exit' to stop the chatbot.")

while True:

    # Get user input
    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        print("Chatbot closed. Goodbye!")
        break

    # Add user message to history
    chat_history.append(
        types.Content(
            role="user",
            parts=[types.Part(text=user_input)]
        )
    )

    try:
        response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=chat_history
    )

        ai_response = response.text

        print("\nGemini:", ai_response)

    # Store AI response in conversation history
        chat_history.append(
        types.Content(
            role="model",
            parts=[types.Part(text=ai_response)]
        )
    )

    except Exception as e:
        print("\nSomething went wrong!")
        print("Error:", e)
        print("Please try again.")