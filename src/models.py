from pydantic import BaseModel, Field
from typing import Optional, List
from uuid import UUID


class ChatMessageListItem(BaseModel):
    role: str = Field(..., description="role as user or assistant")
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = Field(
        "hf.co/LiquidAI/LFM2.5-230M-GGUF:q4_k_m",
        description="name of the model used to generate the response",
    )
    messages: List[ChatMessageListItem]
    temperature: Optional[float] = 0.7


class ChatCompletionResponse(BaseModel):
    id: UUID
    model: str
    response: str
    tokens_consumed: int
    tokens_remaining: int


# document models.
class DocumentProcessRequest(BaseModel):
    content: str
