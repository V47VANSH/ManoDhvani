# import requests

# response = requests.post("http://localhost:11434/api/generate", json={
#     "model": "gemma3:4b",  # or "mistral" or any pulled model
#     "prompt": "What is 2 + 2?",
#     "stream": False
# })

# print("Full Ollama response:")
# print(response.json())


# import whisper

# This will trigger re-download of the model cleanly
# model = whisper.load_model("large-v3")
