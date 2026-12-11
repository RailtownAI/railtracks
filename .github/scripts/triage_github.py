"""GitHub CLI access and step summaries for scheduled PR triage."""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

JsonObject = dict[str, Any]


class GitHub:
    """Read and update one repository using the GitHub CLI."""

    def __init__(self, repository: str):
        self.repository = repository
        self.owner, self.repo = repository.split("/")

    def graphql_nodes(
        self,
        query: str,
        path: tuple[str, ...],
        **variables: str | int,
    ) -> Iterator[JsonObject]:
        """Read every page of a repository connection."""
        cursor = None
        while True:
            payload = {
                "query": query,
                "variables": {
                    "owner": self.owner,
                    "repo": self.repo,
                    "cursor": cursor,
                    **variables,
                },
            }
            connection = json.loads(_gh(["graphql"], payload))["data"]["repository"]
            for key in path:
                connection = connection[key]
            yield from connection["nodes"]
            page = connection["pageInfo"]
            if not page["hasNextPage"]:
                return
            cursor = page["endCursor"]

    def paged(self, path: str, **params: str) -> Iterator[JsonObject]:
        """Read every page of a repository list endpoint."""
        query = urlencode({"per_page": 100, **params})
        endpoint = f"repos/{self.repository}/{path}?{query}"
        pages = json.loads(_gh([endpoint, "--paginate", "--slurp"]))
        for page in pages:
            yield from page

    def compare(self, base: str, head: str) -> Iterator[JsonObject]:
        """Read the commits reachable from head but not from base."""
        endpoint = f"repos/{self.repository}/compare/{base}...{head}?per_page=100"
        pages = json.loads(_gh([endpoint, "--paginate", "--slurp"]))
        for page in pages:
            yield from page["commits"]

    def add_label(self, number: int, label: str) -> None:
        _gh(
            [f"repos/{self.repository}/issues/{number}/labels", "--method", "POST"],
            {"labels": [label]},
        )

    def remove_label(self, number: int, label: str) -> None:
        encoded_label = quote(label, safe="")
        endpoint = f"repos/{self.repository}/issues/{number}/labels/{encoded_label}"
        _gh([endpoint, "--method", "DELETE"], ignore_not_found=True)

    def create_comment(self, number: int, body: str) -> None:
        _gh(
            [f"repos/{self.repository}/issues/{number}/comments", "--method", "POST"],
            {"body": body},
        )


def _gh(
    args: list[str],
    payload: JsonObject | None = None,
    *,
    ignore_not_found: bool = False,
) -> str:
    command = ["gh", "api", *args]
    if payload is not None:
        command += ["--input", "-"]
    if ignore_not_found:
        command.append("--include")
    result = subprocess.run(
        command,
        input=json.dumps(payload) if payload is not None else None,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode and not (
        ignore_not_found and re.match(r"HTTP/\S+ 404\b", result.stdout)
    ):
        raise RuntimeError(f"GitHub API request failed: {result.stderr.strip()!r}")
    return result.stdout


def write_summary(
    heading: str,
    description: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    empty_message: str,
) -> None:
    """Append a Markdown report to the Actions step summary when available."""
    if not (path := os.environ.get("GITHUB_STEP_SUMMARY")):
        return
    lines = [f"### {heading}", "", description, ""]
    if rows:
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
    else:
        lines.append(empty_message)
    with Path(path).open("a", encoding="utf-8") as summary:
        summary.write("\n".join(lines) + "\n\n")
