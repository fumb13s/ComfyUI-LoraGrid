"""ComfyUI HTTP API client."""
import time
import requests


class ComfyUIClient:
    def __init__(self, base_url="http://localhost:8188"):
        self.base_url = base_url.rstrip("/")

    def submit_prompt(self, prompt):
        resp = requests.post(
            f"{self.base_url}/prompt",
            json={"prompt": prompt},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Failed to submit prompt: {resp.status_code} {resp.text}")
        return resp.json()["prompt_id"]

    def get_history(self, prompt_id):
        resp = requests.get(f"{self.base_url}/history/{prompt_id}")
        resp.raise_for_status()
        return resp.json()

    def wait_for_completion(self, prompt_id, poll_interval=1.0, timeout=600):
        start = time.time()
        while time.time() - start < timeout:
            history = self.get_history(prompt_id)
            if prompt_id in history:
                return history
            time.sleep(poll_interval)
        raise TimeoutError(f"Prompt {prompt_id} did not complete within {timeout}s")
