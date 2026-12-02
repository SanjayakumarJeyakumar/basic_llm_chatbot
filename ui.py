
import os
import json
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types



BASE_DIR = Path(__file__).resolve().parent
HISTORY_FILE = BASE_DIR / "chat_history.json"

load_dotenv(BASE_DIR / ".env", override=True)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()

client = genai.Client(api_key=api_key)




st.set_page_config(
    page_title="Basic LLM Chatbot",
    page_icon="🤖",
    layout="wide"
)




st.markdown("""
<style>

/* Main page */
.stApp {
    background-color: #0e1117;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 7rem;
}

/* Right-side token tracker */
.st-key-tracker_panel {
    position: sticky;
    top: 1rem;
    align-self: flex-start;
    background: #171b24;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #303642;
}

/* Token tracker headings */
.st-key-tracker_panel h3 {
    color: #ffffff;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    border-radius: 12px;
    padding: 12px;
}

/* Wide chat input spanning the chat column */
[data-testid="stChatInput"] {
    position: fixed;
    bottom: 0;
    left: 21%;
    width: 56%;
    max-width: none;
    z-index: 999;
    background-color: #0e1117;
    padding: 12px 0;
}

/* Make the actual input use the full available width */
[data-testid="stChatInput"] > div {
    width: 100%;
    max-width: 99%;
}

/* Allow input to expand upward */
[data-testid="stChatInput"] textarea {
    min-height: 55px;
    max-height: 180px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #151923;
}

/* Buttons */
.stButton button {
    border-radius: 8px;
}

/* Hide Streamlit footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)



if "messages" not in st.session_state:

    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as file:
                st.session_state.messages = json.load(file)
        except (json.JSONDecodeError, OSError):
            st.session_state.messages = []

    else:
        st.session_state.messages = []


if "input_tokens" not in st.session_state:
    st.session_state.input_tokens = 0

if "output_tokens" not in st.session_state:
    st.session_state.output_tokens = 0

if "total_tokens" not in st.session_state:
    st.session_state.total_tokens = 0




st.title("🤖 Basic LLM Chatbot")
st.caption("Powered by Google Gemini")




with st.sidebar:

    st.header("⚙️ Settings")

    if st.button("➕ New Chat", use_container_width=True):

        st.session_state.messages = []

        st.session_state.input_tokens = 0
        st.session_state.output_tokens = 0
        st.session_state.total_tokens = 0

        if HISTORY_FILE.exists():
            HISTORY_FILE.unlink()

        st.rerun()

    st.divider()

    st.caption("Gemini AI Assistant")
    st.caption("Model: gemini-3.5-flash-lite")




chat_col, tracker_col = st.columns([3, 1])




with tracker_col:

    with st.container(key="tracker_panel"):

        st.subheader("📊 Token Tracker")

        st.metric(
            "Input Tokens",
            st.session_state.input_tokens
        )

        st.metric(
            "Output Tokens",
            st.session_state.output_tokens
        )

        st.divider()

        st.metric(
            "Total Tokens",
            st.session_state.total_tokens
        )

        st.caption("Usage for this session")



with chat_col:

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])


    # User input
    user_input = st.chat_input("Ask me anything...")




    if user_input:

        # Add user message
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        with st.chat_message("user"):
            st.markdown(user_input)


        try:

            # Prepare conversation history
            history = [

                types.Content(
                    role="user" if msg["role"] == "user" else "model",
                    parts=[types.Part(text=msg["content"])]
                )

                for msg in st.session_state.messages
            ]


            with st.chat_message("assistant"):

                response_placeholder = st.empty()

                ai_response = ""
                usage = None


                # Gemini streaming
                response = client.models.generate_content_stream(

                    model="gemini-3.5-flash-lite",

                    contents=history,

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


                # Display response chunk by chunk
                for chunk in response:

                    if chunk.text:

                        ai_response += chunk.text

                        response_placeholder.markdown(
                            ai_response + "▌"
                        )


                    # Capture token usage
                    if chunk.usage_metadata:
                        usage = chunk.usage_metadata


                response_placeholder.markdown(ai_response)


            # Save AI response
            st.session_state.messages.append({

                "role": "assistant",
                "content": ai_response

            })


            if usage:

                st.session_state.input_tokens += (
                    usage.prompt_token_count or 0
                )

                st.session_state.output_tokens += (
                    usage.candidates_token_count or 0
                )

                st.session_state.total_tokens += (
                    usage.total_token_count or 0
                )




            with open(
                HISTORY_FILE,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    st.session_state.messages,
                    file,
                    indent=4
                )


            # Refresh UI
            st.rerun()


        except Exception as e:

            st.error(f"Something went wrong: {e}")
