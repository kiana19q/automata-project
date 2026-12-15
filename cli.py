import json
import sys


def make_error(
    code: str,
    message: str,
    req_id: str | None = None,
    operation: str | None = None,
    details: dict | None = None,
) -> dict:
    error_obj: dict = {"code": code, "message": message}
    if details is not None:
        error_obj["details"] = details
    return {
        "schema_version": "1.0",
        "request_id": req_id,
        "operation": operation,
        "ok": False,
        "result": None,
        "trace": [],
        "error": error_obj,
    }


def handle_request(raw_input: str) -> dict:
    try:
        payload = json.loads(raw_input)
    except json.JSONDecodeError as exc:
        return make_error("INVALID_JSON", f"Malformed JSON input: {exc}")

    if not isinstance(payload, dict):
        return make_error("INVALID_SCHEMA", "Request payload must be a JSON object.")

    req_id = payload.get("request_id") if isinstance(payload.get("request_id"), str) else None
    operation = payload.get("operation") if isinstance(payload.get("operation"), str) else None

    # Placeholder until validator and operation dispatcher are implemented
    return make_error(
        "UNKNOWN_OPERATION",
        f"Operation '{operation}' is not implemented yet.",
        req_id=req_id,
        operation=operation,
    )


def main() -> None:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")

    raw = sys.stdin.read()
    response = handle_request(raw)
    sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
    sys.exit(0)


if __name__ == "__main__":
    main()
