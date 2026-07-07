import secrets
import hashlib
import uuid
from typing import Dict, Tuple

MOCK_USERS_TABLE: Dict[uuid.UUID, dict] = {}
MOCK_API_KEYS_TABLE: Dict[str, dict] = {}


def create_secure_api_key(prefix: str = "custom_model") -> Tuple[str, str]:
    """
    create a secure api key.
    """
    random_entropy = secrets.token_urlsafe(32)
    raw_api_key = f"{prefix}_{random_entropy}"
    key_hash = hashlib.sha256(raw_api_key.encode("'utf-8")).hexdigest()
    return raw_api_key, key_hash


def create_user_account(tier: str = "Free") -> uuid.UUID:
    """
    create a mock user and save it to the table.
    """
    user_id = uuid.uuid4()
    MOCK_USERS_TABLE[user_id] = {"id": user_id, "tier": tier}
    return user_id


def mint_api_key_for_user(user_id: uuid.UUID) -> str:
    """
    Creates a new api key.
    binds it to the user account.
    assigns 1,000,000 tokens as budget.
    stores the hash.
    returns the key to the user.
    Front end needs to show this only once.
    """
    if user_id not in MOCK_USERS_TABLE:
        raise ValueError("user not in table")

    # generate the api key.
    raw_api_key, key_hash = create_secure_api_key()

    # store the key in the database, along with a record.
    MOCK_API_KEYS_TABLE[key_hash] = {
        "id": uuid.uuid4(),
        "user_id": user_id,
        "tokens": 1_000_000,
        "is_active": True,
    }
    return raw_api_key


def verify_token_budget_from_api_key(api_key: str) -> bool:
    """
    replace later with a neon db function call.
    """
    # first hash the keyy, to find a record from the mocks db.
    incoming_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    key_record = MOCK_API_KEYS_TABLE.get(incoming_hash)

    # check key as it is and in table.
    if not key_record or not key_record.get("is_active"):
        ValueError("Key not available")
    if key_record.get("tokens") <= 0:
        ValueError("tokens exhausted")

    return True


# user_id = create_user_account()
# final_api_key = mint_api_key_for_user(user_id)

# print("user_id = ", user_id)
# print("raw api key = ", final_api_key)
# print("key good for use? = ", verify_token_budget_from_api_key(final_api_key))


# print(MOCK_USERS_TABLE, end="\n\n")
# print(MOCK_API_KEYS_TABLE)
