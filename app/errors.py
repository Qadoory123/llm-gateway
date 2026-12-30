"""OpenAI-shaped error envelope with a fixed taxonomy."""
from fastapi import Request
from fastapi.responses import JSONResponse


class GatewayError(Exception):
    def __init__(self, status: int, message: str, type_: str, code: str,
                 param: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type_
        self.code = code
        self.param = param


def invalid(message: str, code: str = "invalid_request", param: str | None = None):
    return GatewayError(400, message, "invalid_request_error", code, param)


def error_body(err: GatewayError, request_id: str) -> dict:
    return {"error": {"message": err.message, "type": err.type, "code": err.code,
                      "param": err.param, "request_id": request_id}}


async def gateway_error_handler(request: Request, exc: GatewayError) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "unknown")
    return JSONResponse(status_code=exc.status, content=error_body(exc, request_id),
                        headers={"x-request-id": request_id})
