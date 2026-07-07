import httpx
import asyncio

API_KEY = "sk_livemu3U7w3oetZYp4xmjuwvkF6PF0hIB-eZtFIOk8DbXPc"  # Paste the key from your server console
URL = "http://127.0.0.1:8000/v1/chat/completions"


async def test_stream():
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": "lfm-2.5",
        "messages": [
            {
                "role": "user",
                "content": "Write a 3 paragraph story about a cyberpunk samurai.",
            }
        ],
    }

    print("Connecting to stream...\n")

    async with httpx.AsyncClient() as client:
        async with client.stream(
            "POST", URL, headers=headers, json=payload
        ) as response:
            if response.status_code != 200:
                print(f"Gateway Error: {response.status_code}")
                print(await response.aread())
                return

            async for chunk in response.aiter_text():
                print(chunk, end="", flush=True)


if __name__ == "__main__":
    asyncio.run(test_stream())
