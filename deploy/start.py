"""Start either release profile on loopback behind an optional local proxy."""
import argparse
import os
from pathlib import Path

import uvicorn

from stancegraph.studio import create_app


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--web", type=Path, default=root / "web")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    proxy = os.getenv("STANCEGRAPH_TRUSTED_PROXY", "")
    uvicorn.run(create_app(args.data, args.web), host="127.0.0.1", port=args.port,
                proxy_headers=bool(proxy), forwarded_allow_ips=proxy, limit_concurrency=32,
                timeout_keep_alive=5)


if __name__ == "__main__":
    main()

