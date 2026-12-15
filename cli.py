import json
import sys

from core.dispatcher import dispatch_raw_request


def main() -> None:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")

    raw = sys.stdin.read()
    response = dispatch_raw_request(raw)
    sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
    sys.exit(0)


if __name__ == "__main__":
    main()
