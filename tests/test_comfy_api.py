"""Tests for ComfyUI API client."""
import json
from unittest.mock import patch, MagicMock
import pytest
from lora_grid.comfy_api import ComfyUIClient


@patch("lora_grid.comfy_api.requests")
def test_submit_prompt(mock_requests):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"prompt_id": "abc-123", "number": 1}
    mock_requests.post.return_value = mock_resp

    client = ComfyUIClient("http://localhost:8188")
    prompt_id = client.submit_prompt({"1": {"inputs": {}, "class_type": "Test"}})
    assert prompt_id == "abc-123"
    mock_requests.post.assert_called_once()


@patch("lora_grid.comfy_api.requests")
def test_get_history(mock_requests):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "abc-123": {"outputs": {"10": {"images": [{"filename": "test.png", "subfolder": "", "type": "output"}]}}}
    }
    mock_requests.get.return_value = mock_resp

    client = ComfyUIClient("http://localhost:8188")
    history = client.get_history("abc-123")
    assert "abc-123" in history


@patch("lora_grid.comfy_api.requests")
def test_wait_for_completion(mock_requests):
    mock_resp_empty = MagicMock()
    mock_resp_empty.status_code = 200
    mock_resp_empty.json.return_value = {}

    mock_resp_done = MagicMock()
    mock_resp_done.status_code = 200
    mock_resp_done.json.return_value = {
        "abc-123": {"outputs": {"10": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}}
    }

    mock_requests.get.side_effect = [mock_resp_empty, mock_resp_done]

    client = ComfyUIClient("http://localhost:8188")
    result = client.wait_for_completion("abc-123", poll_interval=0.01)
    assert "abc-123" in result
