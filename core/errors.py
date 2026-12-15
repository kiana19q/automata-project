from typing import Any

SCHEMA_VERSION = "1.0"

ERROR_CODES = {
    "INVALID_JSON",
    "INVALID_SCHEMA",
    "UNSUPPORTED_VERSION",
    "UNKNOWN_OPERATION",
    "INVALID_MODEL_TYPE",
    "INVALID_MODEL",
    "INVALID_STATE",
    "INVALID_TRANSITION",
    "INVALID_ALPHABET",
    "INVALID_WORD",
    "INVALID_REGEX",
    "INVALID_GRAMMAR",
    "INVALID_OPTIONS",
    "INTERNAL_ERROR",
}


class ContractError(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code if code in ERROR_CODES else "INTERNAL_ERROR"
        self.message = message or "An error occurred."
        self.details = details


def make_success(
    request_id: str,
    operation: str,
    result: dict[str, Any],
    trace: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "request_id": request_id,
        "operation": operation,
        "ok": True,
        "result": result,
        "trace": trace,
    }


def make_error(
    code: str,
    message: str,
    request_id: str | None = None,
    operation: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    error_obj: dict[str, Any] = {
        "code": code if code in ERROR_CODES else "INTERNAL_ERROR",
        "message": message or "An error occurred.",
    }
    if details is not None:
        error_obj["details"] = details

    return {
        "schema_version": SCHEMA_VERSION,
        "request_id": request_id,
        "operation": operation,
        "ok": False,
        "result": None,
        "trace": [],
        "error": error_obj,
    }
