import google.generativeai as genai
import os


# Suppress TensorFlow warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"



# Configure Gemini API
genai.configure(api_key="AIzaSyDqPO3A0Aq72eQDVihHl2y2lfmE-kphgLg")

# Initialize model
model = genai.GenerativeModel("gemini-2.5-flash")

# Create a persistent chat session (keeps history automatically)
chat = model.start_chat(history=[])

print("Bot: Hello, how can I help you?")

while True:
    user_input = input("You: ")

    # Optional: allow exit
    if user_input.lower() in ["exit", "quit", "bye"]:
        print("Bot: Goodbye!")
        break

    # Send message to Gemini
    response = chat.send_message(user_input)

    # Get model response
    model_response = response.text.strip()
    print(f"Bot: {model_response}\n")