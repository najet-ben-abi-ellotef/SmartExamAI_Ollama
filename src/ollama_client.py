"""Minimal client for the local Ollama chat API."""
import json
import requests


class OllamaClient:
    def __init__(self, model="gemma3:4b", url="http://localhost:11434/api/chat", timeout=300):
        self.model = model
        self.url = url
        self.timeout = timeout

    def chat(self, prompt):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0, "num_predict": 500},
        }
        response = requests.post(self.url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        content = response.json().get("message", {}).get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ollama returned an empty response.")
        result = json.loads(content)
        if not isinstance(result, dict):
            raise ValueError("Ollama response is not a JSON object.")
        return result
