from fastapi import FastAPI, Request, Depends
import logfire
from contextlib import asynccontextmanager
import uvicorn
import uuid
import secrets
from httpx import AsyncClient, Timeout, TimeoutException
from src.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessageListItem,
)
import json
import hashlib
from fastapi.security import HTTPBearer

from src.apikey import MOCK_API_KEYS_TABLE, MOCK_USERS_TABLE


OLLAMA_MODEL = "hf.co/LiquidAI/LFM2.5-230M-GGUF:q4_k_m"

# configure logfire.
logfire.configure()

# create the bearer scheme.
bearer_scheme = HTTPBearer()


# create a user and a token API key for testing.
#####################################################################################
def create_test_environment() -> str:
    """
    create the user and api key for the user.
    """
    user_id = uuid.uuid4()
    MOCK_USERS_TABLE[user_id] = {"id": user_id, "tier": "Free"}
    raw_api_key = "Bearer" + secrets.token_urlsafe(32)
    key_hash = hashlib.sha256(raw_api_key.encode("utf-8")).hexdigest()
    MOCK_API_KEYS_TABLE[key_hash] = {
        "id": uuid.uuid4(),
        "user_id": user_id,
        "tokens_balance": 1000,
        "is_active": True,
    }
    return raw_api_key


TEST_API_KEY = create_test_environment()
print(f"Testing api key = {TEST_API_KEY}")

#####################################################################################


# ----------------------------------------------------------------------------------
# middleware class definition.
class CustomMiddlewareForTokens:
    def __init__(self, app):
        """
        saves the asgi app.
        """
        self.app = app

    async def __call__(self, scope, receive, send):
        # only http requests to process.
        if not scope["type"] == "http":
            return await self.app(scope, receive, send)

        # allow the docs, redocs and openapi.json files to work.
        docs_path = scope.get("path", "")
        if docs_path in ["/docs", "/openapi.json", "/redoc"]:
            await self.app(scope, receive, send)

        # extract the headers from the scope. if none available,
        # if none available, return list.
        headers_from_request = dict(scope.get("headers", []))

        # get the authorization header.
        auth_header = headers_from_request.get(b"authorization", b"").decode("utf-8")

        # if bearer not in API key, send error response.
        if not auth_header.startswith("Bearer "):
            await self._send_raw_error_response(
                send, 401, {"error": "token limits exceeded"}
            )
            return

        # here we do the rate limit or tokens check,
        # for now, a simulated check, by getting the api key.
        api_key = auth_header.split(" ")[1]
        # check key as it is and in table.
        key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
        key_record = MOCK_API_KEYS_TABLE.get(key_hash)

        if not key_record or not key_record.get("is_active"):
            await self._send_raw_error_response(
                send, 401, {"error": "API Key for user is not available"}
            )
            return
        if key_record.get("tokens_balance") <= 0:
            await self._send_raw_error_response(
                send, 429, {"error": "Token budget is exhausted"}
            )
            return

        # set the keyhash in the request state object.
        scope["state"] = scope.get("state", {})
        scope["state"]["key_hash"] = key_hash
        await self.app(scope, receive, send)

    async def _send_raw_error_response(self, send, status_code: int, payload: dict):
        """
        send a raw ASGI Response.
        """
        response_body = json.dumps(payload).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(response_body)).encode("utf-8")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": response_body})


# ---------------------------------------------------------------------------------------------


@asynccontextmanager
async def custom_lifespan(app: FastAPI):
    print("starting app")
    # creating the http async client.
    ollama_client = AsyncClient(
        base_url="http://localhost:11434/", timeout=Timeout(20.0)
    )
    # yielding the client here, gets saved to request object.
    # then we can get it using request.state.client.
    yield {"ollama_client": ollama_client}

    print("shutting down app")
    await ollama_client.aclose()


app = FastAPI(title="AI API Gateway", lifespan=custom_lifespan, debug=True)
app.add_middleware(CustomMiddlewareForTokens)
logfire.instrument_fastapi(app)


@app.post("/v1/models/completions", response_model=ChatCompletionResponse)
async def generate_response(
    request: Request,
    body: ChatCompletionRequest,
    api_token: str = Depends(bearer_scheme),
) -> ChatCompletionResponse:
    """
    will only execute if the api key exists or has tokens budget.
    """
    # extract the key_hash from scope to get the keyrecord.
    key_hash = request.scope["state"]["key_hash"]
    key_record = MOCK_API_KEYS_TABLE[key_hash]
    last_user_prompt = body.messages[-1].content if body.messages else ""

    # create ollama's payload.
    ollama_payload = {
        "model": OLLAMA_MODEL,
        "prompt": last_user_prompt,
        "stream": False,
    }

    # try catch block for getting the response from ollama or raise exception.
    try:
        ollama_response = await request.state.ollama_client.post(
            "/api/generate", json=ollama_payload
        )
        # if response generation has failed, then send error response, not token cuts.
        if not ollama_response.status_code == 200:
            return ChatCompletionResponse(
                id=uuid.uuid4(),
                model=OLLAMA_MODEL,
                response="Error: failed to generate a response from ollama",
                tokens_consumed=0,
                tokens_remaining=key_record["tokens_balance"],
            )

        # if response has generated, do token cuts and send out the response.
        data = ollama_response.json()
        ai_response_text = data.get("response", "")
        input_tokens = len(last_user_prompt) // 4
        output_tokens = len(ai_response_text) // 4
        total = max(1, input_tokens + output_tokens)
        # reduce tokens from the database, for that user of that api key.
        key_record["tokens_balance"] = max(1, key_record["tokens_balance"]) - total
        return ChatCompletionResponse(
            id=uuid.uuid4(),
            model=OLLAMA_MODEL,
            response=ai_response_text,
            tokens_consumed=total,
            tokens_remaining=key_record["tokens_balance"],
        )

    except TimeoutException:
        return ChatCompletionResponse(
            id=uuid.uuid4(),
            model=OLLAMA_MODEL,
            response="Error: failed to generate a response in the given time",
            tokens_consumed=0,
            tokens_remaining=key_record["tokens_balance"],
        )


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
