# Ce fichier communique avec Ollama et récupère la réponse de Gemma
import json
import requests


class OllamaClient:

    def __init__(
        self,
        model="gemma3:4b",
        url="http://localhost:11434/api/chat",
        timeout=300
    ):
        self.model = model
        self.url = url
        self.timeout = timeout

    def chat(self, prompt):

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 300
            }
        }

        response = requests.post(
            self.url,
            json=payload,
            timeout=self.timeout
        )

        response.raise_for_status()

        content = response.json().get(
            "message", {}
        ).get("content", "")

        if not content.strip():
            raise ValueError("Ollama returned an empty response.")

        result = json.loads(content)

        return result
