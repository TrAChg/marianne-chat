import hashlib
import re

from fastapi import Request, Response

from app.core.rate_limit import extract_client_ip

CLIENT_ID_HEADER = "X-Client-ID"
CLIENT_ID_COOKIE = "marianne_client_id"
CLIENT_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")


def _is_valid_client_id(value: str | None) -> bool:
    return bool(value and CLIENT_ID_PATTERN.match(value))


def resolve_client_id(request: Request, response: Response) -> str:
    header_id = request.headers.get(CLIENT_ID_HEADER)
    if _is_valid_client_id(header_id):
        assert header_id is not None
        if request.cookies.get(CLIENT_ID_COOKIE) != header_id:
            response.set_cookie(
                key=CLIENT_ID_COOKIE,
                value=header_id,
                httponly=True,
                samesite="lax",
                max_age=31536000,
            )
        return header_id

    cookie_id = request.cookies.get(CLIENT_ID_COOKIE)
    if _is_valid_client_id(cookie_id):
        assert cookie_id is not None
        return cookie_id

    client_ip = extract_client_ip(request)
    digest = hashlib.sha256(client_ip.encode("utf-8")).hexdigest()[:24]
    return f"ip-{digest}"
