import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
	print("API key not found. Check your .env file.")

else:
	try:
		client = genai.Client(api_key=api_key)

		print("\nAvailable Gemini models:\n")

		for model in client.models.list():
			actions = model.supported_actions or []

			if "generateContent" in actions:
				print(model.name)

		client.close()

	except Exception as e:
		print("Error retrieving models:", e)
