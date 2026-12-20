import re
import uuid

from fastapi import Request, Response

CLIENT_ID_HEADER = "X-Client-ID"
CLIENT_ID_COOKIE = "marianne_client_id"
CLIENT_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")
CLIENT_ID_COOKIE_MAX_AGE = 31536000


def _is_valid_client_id(value: str | None) -> bool:
    return bool(value and CLIENT_ID_PATTERN.match(value))


def _set_client_cookie(response: Response, client_id: str) -> None:
    response.set_cookie(
        key=CLIENT_ID_COOKIE,
        value=client_id,
        httponly=True,
        samesite="lax",
        max_age=CLIENT_ID_COOKIE_MAX_AGE,
    )


def resolve_client_id(request: Request, response: Response) -> str:
    header_id = request.headers.get(CLIENT_ID_HEADER)
    if _is_valid_client_id(header_id):
        assert header_id is not None
        if request.cookies.get(CLIENT_ID_COOKIE) != header_id:
            _set_client_cookie(response, header_id)
        return header_id

    cookie_id = request.cookies.get(CLIENT_ID_COOKIE)
    if _is_valid_client_id(cookie_id):
        assert cookie_id is not None
        return cookie_id

    generated_id = str(uuid.uuid4())
    _set_client_cookie(response, generated_id)
    return generated_id
