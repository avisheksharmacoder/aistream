from fastapi import FastAPI, Request, Depends, HTTPException
from fastapi.responses import StreamingResponse
import logfire
from contextlib import asynccontextmanager
import uvicorn
import asyncio
from asyncio.queues import Queue
import uuid
import secrets
from httpx import AsyncClient, Timeout, TimeoutException
from src.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessageListItem,
    DocumentProcessRequest,
)
import json
import hashlib
from fastapi.security import HTTPBearer

from src.apikey import MOCK_API_KEYS_TABLE, MOCK_USERS_TABLE


OLLAMA_MODEL = "hf.co/LiquidAI/LFM2.5-230M-GGUF:q4_k_m"

MOCK_TASKS_TABLE = {}

# Structure of a task record:
# MOCK_TASKS_TABLE[task_id] = {
#     "id": str(task_id),
#     "status": "pending" | "processing" | "completed" | "failed",
#     "result": str | None,
#     "error": str | None
# }


# configure logfire.
logfire.configure()

# create the bearer scheme.
bearer_scheme = HTTPBearer()


# 2 service functions.
#####################################################################################
# create a user and a token API key for testing.
def create_test_environment() -> str:
    """
    create the user and api key for the user.
    """
    user_id = uuid.uuid4()
    MOCK_USERS_TABLE[user_id] = {"id": user_id, "tier": "Free"}
    raw_api_key = "sk_live" + secrets.token_urlsafe(32)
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


# deduct the budget
async def deduct_tokens_from_api_key(key_hash: str, tokens_used: int) -> None:
    key_record = MOCK_API_KEYS_TABLE[key_hash]
    if key_record:
        key_record["tokens_balance"] = max(
            1, key_record["tokens_balance"] - tokens_used
        )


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
            return

        # extract the headers from the scope. if none available,
        # if none available, return list.
        headers_from_request = dict(scope.get("headers", []))

        # get the authorization header.
        auth_header = headers_from_request.get(b"authorization", b"").decode("utf-8")

        # if bearer not in API key, send error response.
        if not auth_header.lower().startswith("bearer "):
            print(f"[DEBUG] auth_header failed: {auth_header}")
            await self._send_raw_error_response(
                send, 401, {"error": "Missing or invalid Bearer token"}
            )
            return

        # here we do the rate limit or tokens check,
        # for now, a simulated check, by getting the api key.
        api_key = auth_header[7:].strip()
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


# background worker.
async def document_procesing_worker(queue: Queue, ollama_client: AsyncClient):
    """
    This background worker processes the documents received from the user
    one by one and does not block the main event loop of fastapi.
    So the main loop that processes incoming requests remain responsive.
    """
    print("[WORKER] background worker has started !!")
    while True:
        try:
            current_task_data = await queue.get()
            task_id = current_task_data["task_id"]
            task_document_content = current_task_data["content"]

            # we assume the MOCK_TASKS_TABLE has the record, so we update the tasks entry.
            print(f"[WORKER] Picked up task at task id = {task_id}")
            MOCK_TASKS_TABLE[task_id]["status"] = "processing"

            # async hold for 5 sec, to simulate a heeavy processing
            await asyncio.sleep(5)

            # dummy summary result.
            summary: int = (
                f"result of document {task_id} = {len(task_document_content)}"
            )

            # update the central state table.
            MOCK_TASKS_TABLE[task_id]["status"] = "completed"
            MOCK_TASKS_TABLE[task_id]["result"] = summary
            print(f"worker has completed task {task_id}")
            # done.

        except Exception as e:
            print(f"error processing task {task_id} = {str(e)}")
            if task_id in MOCK_TASKS_TABLE:
                MOCK_TASKS_TABLE[task_id]["error"] = str(e)
                MOCK_TASKS_TABLE[task_id]["status"] = "error"

        except asyncio.CancelledError:
            print("Worker task is cancelled")
            break

        finally:
            queue.task_done()


@asynccontextmanager
async def custom_lifespan(app: FastAPI):
    print("starting app")
    # creating the http async client.
    ollama_client = AsyncClient(
        base_url="http://localhost:11434/", timeout=Timeout(20.0)
    )

    # create the async task queue.
    tasks_queue = Queue()
    document_task_worker = asyncio.create_task(
        document_procesing_worker(ollama_client=ollama_client, queue=tasks_queue)
    )

    # yielding the client here, gets saved to request object.
    # then we can get it using request.state.client.
    yield {"ollama_client": ollama_client, "document_queue": tasks_queue}

    print("shutting down app")
    document_task_worker.cancel()
    await asyncio.gather(document_task_worker, return_exceptions=True)
    await ollama_client.aclose()


app = FastAPI(title="AI API Gateway", lifespan=custom_lifespan, debug=True)
app.add_middleware(CustomMiddlewareForTokens)
logfire.instrument_fastapi(app)


####################################################################################################
# document ingestion route.
@app.post("/v1/documents/process", status_code=202)
async def process_documents(request: Request, user_doc: DocumentProcessRequest):
    """
    Accepts the document, assigns a task id,
    Puts the document in the async queue for processing,
    returns a 202 response to the user that the document is in processing.
    """

    task_id = uuid.uuid4()

    MOCK_TASKS_TABLE[task_id] = {
        "id": task_id,
        "status": "pending",
        "result": None,
        "error": None,
    }

    queue: Queue = request.state.document_queue
    await queue.put({"task_id": task_id, "content": user_doc.content})

    print(f"[WORKER] Ingested Task {task_id}. returning receipt")
    return {
        "task_id": task_id,
        "status": "pending",
        "message": "Document processing initiated in the background. ",
    }


#####################################################################################################
# document view route. To check the status of the document that is currently being processed.
@app.get("/v1/documents/{task_id}")
async def fetch_document_processing_status(
    request: Request, task_id: uuid.UUID
) -> dict:
    """
    allows the users to check the status of the document processing status.
    """
    user_doc = MOCK_TASKS_TABLE[task_id]
    if not user_doc:
        raise HTTPException(status_code=404, detail="Task not found")
    return user_doc


#####################################################################################################
# chat completion route.
@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def generate_response(
    request: Request,
    body: ChatCompletionRequest,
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
        "stream": True,
    }

    async def event_generator():
        input_tokens = len(last_user_prompt) // 4
        output_tokens = 0

        try:
            async with request.state.ollama_client.stream(
                "POST", url="/api/generate", json=ollama_payload
            ) as ollama_response:
                if not ollama_response.status_code == 200:
                    yield f"data: {json.dumps({'error': 'failed to generate stream response'})}"
                    return

                # now iterate over the raw bytes and send to client.
                async for chunk in ollama_response.aiter_lines():
                    if chunk:
                        data = json.loads(chunk)
                        data_chunk = data.get("response", "")
                        output_tokens += len(data_chunk) // 4
                        yield f"data: {json.dumps({'response': data_chunk})}\n\n"
                        if data.get("done"):
                            break

            # send the termination signal.
            yield "data: [DONE]\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

        finally:
            total_tokens_used = max(1, input_tokens + output_tokens)
            asyncio.create_task(deduct_tokens_from_api_key(key_hash, total_tokens_used))

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000)
