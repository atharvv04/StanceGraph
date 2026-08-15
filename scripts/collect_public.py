"""Fetch a bounded list of public pages; raw content stays in the local work directory."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

from trafilatura import bare_extraction

AGENT = "StanceGraphResearch/0.1"
LIMIT = 3_000_000


class ExplicitRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Collector:
    def __init__(self):
        self.opener = build_opener(ExplicitRedirects())
        self.robots = {}
        self.last_request = {}
        self.host_delays = {}

    def get(self, url):
        host = urlsplit(url).netloc
        delay = self.host_delays.get(host, 1.0)
        time.sleep(max(0, delay - (time.monotonic() - self.last_request.get(host, 0))))
        self.last_request[host] = time.monotonic()
        return self.opener.open(Request(url, headers={"User-Agent": AGENT}), timeout=12)

    def robot_policy(self, origin):
        if origin in self.robots:
            return self.robots[origin]
        parser = RobotFileParser()
        try:
            with self.get(origin + "/robots.txt") as response:
                body = response.read(200_000)
            parser.parse(body.decode("utf-8", errors="replace").splitlines())
            rate = parser.request_rate(AGENT)
            delay = parser.crawl_delay(AGENT) or 1.0
            if rate:
                delay = max(delay, rate.seconds / rate.requests)
            self.host_delays[urlsplit(origin).netloc] = max(1.0, delay)
        except HTTPError as exc:
            if exc.code in {404, 410}:
                parser.allow_all = True
            else:
                raise RuntimeError(f"robots_http_{exc.code}") from exc
        self.robots[origin] = parser
        return parser

    def download(self, url):
        for _ in range(5):
            parts = urlsplit(url)
            if parts.scheme != "https" or not parts.hostname or parts.username:
                raise RuntimeError("unsupported_url")
            if not self.robot_policy(f"https://{parts.netloc}").can_fetch(AGENT, url):
                raise RuntimeError("robots_disallowed")
            try:
                with self.get(url) as response:
                    content_type = response.headers.get_content_type()
                    if content_type not in {"text/html", "application/xhtml+xml"}:
                        raise RuntimeError(f"unsupported_content:{content_type}")
                    data = response.read(LIMIT + 1)
                    if len(data) > LIMIT:
                        raise RuntimeError("body_too_large")
                    return url, data
            except HTTPError as exc:
                if exc.code not in {301, 302, 303, 307, 308} or not exc.headers.get("Location"):
                    raise
                url = urljoin(url, exc.headers["Location"])
        raise RuntimeError("redirect_limit")


def read_candidates(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def collect(discovery, output, selected_ids):
    candidates = read_candidates(discovery)
    known_ids = {candidate["id"] for candidate in candidates}
    if len(known_ids) != len(candidates) or "" in known_ids:
        raise ValueError("discovery IDs must be unique and nonempty")
    if selected_ids - known_ids:
        raise ValueError(f"unknown discovery IDs: {sorted(selected_ids - known_ids)}")
    output.mkdir(parents=True, exist_ok=True)
    snapshots = output / "snapshots"
    snapshots.mkdir(exist_ok=True)
    collector = Collector()
    with (output / "attempts.jsonl").open("w", encoding="utf-8") as log:
        for candidate in candidates:
            record = dict(candidate)
            if selected_ids and record["id"] not in selected_ids:
                continue
            try:
                final_url, data = collector.download(candidate["url"])
                body_hash = sha256(data).hexdigest()
                (snapshots / f"{body_hash}.html").write_bytes(data)
                record.update(status="retrieved", final_url=final_url, body_sha256=body_hash)
                extracted = bare_extraction(data, url=final_url, with_metadata=True)
                if extracted and extracted.text:
                    (snapshots / f"{record['id']}.txt").write_text(extracted.text, encoding="utf-8")
                    record.update(date_candidate=extracted.date, title_candidate=extracted.title,
                                  extracted_characters=len(extracted.text))
            except (HTTPError, URLError, OSError, RuntimeError, ValueError) as exc:
                record["error"] = str(exc)
                record.setdefault("status", "unavailable")
            record["retrieved_at"] = datetime.now(timezone.utc).isoformat()
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            print(record["id"], record["status"], record.get("error", ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("discovery", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--id", action="append", default=[], help="Limit retrieval to this discovery ID.")
    arguments = parser.parse_args()
    collect(arguments.discovery, arguments.output, set(arguments.id))


if __name__ == "__main__":
    main()
