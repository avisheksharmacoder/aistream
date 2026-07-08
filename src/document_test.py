import httpx
import time

API_KEY = "sk_livemHaAF0BQ80zfBUTTL6cKBTNSce0Ln9-EBJ1cabf1SX8"
BASE_URL = "http://127.0.0.1:8000"
headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}


def test_async_processing():
    payload = {
        "content": "Long string text representing a massive uploaded data artifact..."
    }

    # 1. Submit the document
    print("Submitting document for processing...")
    response = httpx.post(
        f"{BASE_URL}/v1/documents/process", headers=headers, json=payload
    )
    print(f"Ingestion Response: {response.status_code}")
    print(response.json())

    task_id = response.json()["task_id"]

    # 2. Poll the status until completion
    while True:
        print("\nChecking task status...")
        status_resp = httpx.get(f"{BASE_URL}/v1/documents/{task_id}", headers=headers)
        data = status_resp.json()
        print(f"Status: {data['status']}")

        if data["status"] in ["completed", "failed"]:
            print(f"\nFinal Task Result: {data}")
            break

        time.sleep(1.5)


if __name__ == "__main__":
    test_async_processing()
