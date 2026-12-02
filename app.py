
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
import json
from pathlib import Path
# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables
load_dotenv(BASE_DIR / ".env", override=True)

MAX_MESSAGES = 10

# Load API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# Create Gemini client
client = genai.Client(api_key=api_key)

# Create conversation history
chat_history = []

HISTORY_FILE = Path(__file__).resolve().parent / "chat_history.json"# Load previous conversation history
try:
    with open(HISTORY_FILE, "r", encoding="utf-8") as file:
        saved_history = json.load(file)

    chat_history = [
        types.Content.model_validate(message)
        for message in saved_history
    ]

    print("Previous conversation loaded!")

except FileNotFoundError:
    chat_history = []
    print("Starting a new conversation!")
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
        # Send conversation history using streaming
        response = client.models.generate_content_stream(
            model="gemini-3.5-flash-lite",
            contents=chat_history,
            config=types.GenerateContentConfig(
                system_instruction="""
                You are a friendly AI tutor.
                Explain concepts in simple language.
                Give practical examples.
                Use headings and bullet points.
                """,
                temperature=0.5,
                max_output_tokens=500
            )
        )

        # Store complete AI response
        ai_response = ""

        # Store token usage metadata
        usage = None

        print("\nGemini: ", end="", flush=True)

        # Receive and display response chunks
        for chunk in response:

            if chunk.text:
                print(chunk.text, end="", flush=True)
                ai_response += chunk.text

            # Capture latest usage metadata
            if chunk.usage_metadata:
                usage = chunk.usage_metadata

        print()

        # Save AI response in conversation history
        if ai_response:
            chat_history.append(
                types.Content(
                    role="model",
                    parts=[types.Part(text=ai_response)]
                )
            )

        # Save conversation history
        with open(HISTORY_FILE, "w", encoding="utf-8") as file:
            json.dump(
        [message.model_dump(exclude_none=True) for message in chat_history],
        file,
        indent=4
    )

        print("Conversation saved!")

        # Limit conversation history


        if len(chat_history) > MAX_MESSAGES:
            chat_history = chat_history[-MAX_MESSAGES:]

        # Display token usage
        print("\n--- Token Usage ---")

        if usage:
            print("Input Tokens:", usage.prompt_token_count)
            print("Output Tokens:", usage.candidates_token_count)
            print("Total Tokens:", usage.total_token_count)
        else:
            print("Token usage metadata unavailable.")

    except Exception as e:
        print("\nSomething went wrong!")
        print("Error:", e)
        print("Please try again.")
