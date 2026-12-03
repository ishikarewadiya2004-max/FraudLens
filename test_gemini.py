
import os
from dotenv import load_dotenv
from google import genai

# Load API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("ERROR: Gemini API key not found.")
    print("Check your .env file.")
else:
    try:
        # Connect to Gemini
        client = genai.Client(api_key=api_key)

        # Send a test message
        response = client.models.generate_content(
           model="gemini-3.5-flash-lite",
            contents="Introduce yourself in one sentence."
        )

        print("\nSUCCESS! Gemini API is connected.")
        print("\nGemini Response:")
        print(response.text)

        client.close()

    except Exception as e:
        print("\nGemini connection failed.")
        print("Error:", e)
