import requests
import json
import time

BASE_URL = "http://localhost:5000"

def test_health():
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Health Check: {response.status_code}")
        print(response.json())
    except Exception as e:
        print(f"Health Check Failed: {e}")

def test_chat():
    # 1. Ask a question
    payload = {"message": "What is APR?"}
    try:
        response = requests.post(f"{BASE_URL}/chat", json=payload)
        print(f"\nQ: What is APR?")
        print(f"A: {response.json().get('response')}")
    except Exception as e:
        print(f"Chat Failed: {e}")
        
    # 2. Ask a follow-up (testing memory)
    payload = {"message": "How is it different from interest rate?"}
    try:
        response = requests.post(f"{BASE_URL}/chat", json=payload)
        print(f"\nQ: How is it different from interest rate?")
        print(f"A: {response.json().get('response')}")
    except Exception as e:
        print(f"Chat Failed: {e}")

if __name__ == "__main__":
    print("Note: Ensure app.py is running in a separate terminal.")
    # We can't easily run the app and test it in the same script without threading/subprocesses
    # For this environment, I will just create this script for the user or manual testing.
    pass
