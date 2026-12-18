"""Notify linked issues when their last open PR closes without merging."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

from triage_github import GitHub, JsonObject, write_summary

CLOSED_PRS_QUERY = """
query($owner: String!, $repo: String!, $cursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequests(
      states: CLOSED
      orderBy: { field: UPDATED_AT, direction: DESC }
      first: 50
      after: $cursor
    ) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        merged
        closedAt
        updatedAt
        closingIssuesReferences(first: 20) {
          nodes {
            number
            repository { nameWithOwner }
            state
            labels(first: 20) { nodes { name } }
            closedByPullRequestsReferences(first: 20, includeClosedPrs: false) {
              nodes { state }
            }
          }
        }
      }
    }
  }
}
"""


def _eligible_issues(
    pr: JsonObject, *, repository: str, tracking_label: str, help_wanted_label: str
) -> Iterator[int]:
    for issue in pr["closingIssuesReferences"]["nodes"]:
        if issue["repository"]["nameWithOwner"].lower() != repository:
            continue
        if issue["state"] != "OPEN":
            continue
        labels = {label["name"].lower() for label in issue["labels"]["nodes"]}
        if tracking_label in labels or help_wanted_label not in labels:
            continue
        if any(
            other["state"] == "OPEN"
            for other in issue["closedByPullRequestsReferences"]["nodes"]
        ):
            continue
        yield issue["number"]


def notify_closed_prs(
    github: GitHub,
    *,
    tracking_label: str = "kind:tracking",
    help_wanted_label: str = "help wanted",
    lookback_hours: float = 48,
    dry_run: bool = False,
    now: datetime | None = None,
) -> None:
    """Post at most one notice per eligible issue and summarize the scan."""
    if not math.isfinite(lookback_hours) or lookback_hours <= 0:
        raise ValueError(f"Invalid LOOKBACK_HOURS: {lookback_hours!r}")
    cutoff = (now or datetime.now(UTC)) - timedelta(hours=lookback_hours)
    repository = github.repository.lower()
    tracking_label = tracking_label.lower()
    help_wanted_label = help_wanted_label.lower()
    scanned = 0
    latest_closure: dict[int, tuple[datetime, int]] = {}
    for pr in github.graphql_nodes(CLOSED_PRS_QUERY, ("pullRequests",)):
        if datetime.fromisoformat(pr["updatedAt"]) < cutoff:
            break
        if pr["merged"] or not pr["closedAt"]:
            continue
        closed_at = datetime.fromisoformat(pr["closedAt"])
        if closed_at < cutoff:
            continue

        scanned += 1
        closure = (closed_at, pr["number"])
        issues = _eligible_issues(
            pr,
            repository=repository,
            tracking_label=tracking_label,
            help_wanted_label=help_wanted_label,
        )
        for issue in issues:
            # The API sorts by the last update, which may be later than the closure.
            latest_closure[issue] = max(closure, latest_closure.get(issue, closure))

    contributing = (
        f"https://github.com/{github.repository}/blob/main/CONTRIBUTING.md"
        "#claiming-an-issue"
    )
    rows = []
    action = "would comment" if dry_run else "commented"
    for issue, (_, pr) in latest_closure.items():
        marker = f"<!-- pr-closed-notice:pr-{pr} -->"
        if any(
            marker in (comment.get("body") or "")
            for comment in github.paged(f"issues/{issue}/comments")
        ):
            continue
        if not dry_run:
            body = (
                f"{marker}\n"
                f"PR #{pr} was closed without merging, so this issue is open again "
                "for anyone to pick up.\n\n"
                f"See [CONTRIBUTING.md]({contributing}) for how to claim it."
            )
            github.create_comment(issue, body)
        print(f"{action} on #{issue} for closed #{pr}.")
        rows.append((f"#{pr}", f"#{issue}", action))

    print(
        f"Scanned {scanned} unmerged PR(s) closed in the last {lookback_hours:g}h, "
        f"{len(rows)} notice(s)."
    )
    write_summary(
        "Closed-PR issue notices (dry run)" if dry_run else "Closed-PR issue notices",
        f"Scanned **{scanned}** unmerged PR(s) closed in the last **{lookback_hours:g}h**.",
        ("Closed PR", "Issue", "Action"),
        rows,
        "No issues needed a notice.",
    )


def main() -> None:
    env = os.environ
    notify_closed_prs(
        GitHub(env["GITHUB_REPOSITORY"]),
        tracking_label=env.get("TRACKING_LABEL") or "kind:tracking",
        help_wanted_label=env.get("HELP_WANTED_LABEL") or "help wanted",
        lookback_hours=float(env.get("LOOKBACK_HOURS") or 48),
        dry_run=env.get("DRY_RUN") == "true",
    )


if __name__ == "__main__":
    main()
