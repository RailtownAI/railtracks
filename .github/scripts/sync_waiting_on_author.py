"""Sync PR waiting and stale labels from current reviews and author activity."""

from __future__ import annotations

import os
from datetime import datetime

from triage_github import GitHub, JsonObject, write_summary

OPEN_PRS_QUERY = """
query($owner: String!, $repo: String!, $cursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequests(states: OPEN, first: 50, after: $cursor) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        isDraft
        reviewDecision
        headRefOid
        author { login }
        labels(first: 30) { nodes { name } }
      }
    }
  }
}
"""

ACTIVE_REVIEWS_QUERY = """
query($owner: String!, $repo: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      latestOpinionatedReviews(first: 100, after: $cursor, writersOnly: true) {
        pageInfo { hasNextPage endCursor }
        nodes { state submittedAt commit { oid } }
      }
    }
  }
}
"""


def _author_pushed(github: GitHub, pr: JsonObject, reviewed: str) -> bool:
    """Report whether the author added a commit of their own since the review."""
    head = pr["headRefOid"]
    if head == reviewed:
        return False
    number = pr["number"]
    login = pr["author"]["login"]
    # Updating the branch moves the head too, and carries in commits the author wrote
    # on the base branch, so only commits belonging to the PR count as a response.
    own = {commit["sha"] for commit in github.paged(f"pulls/{number}/commits")}
    return any(
        commit["sha"] in own
        and len(commit["parents"]) == 1
        and (commit.get("author") or {}).get("login") == login
        for commit in github.compare(reviewed, head)
    )


def _author_posted(github: GitHub, number: int, login: str, since: str) -> bool:
    """Report whether the author commented or submitted a review after a moment."""
    moment = datetime.fromisoformat(since)
    sources = (
        (f"issues/{number}/comments", "created_at", {"since": since}),
        (f"pulls/{number}/comments", "created_at", {"since": since}),
        # A review carrying only a summary reaches neither comments endpoint.
        (f"pulls/{number}/reviews", "submitted_at", {}),
    )
    for path, stamp, params in sources:
        for item in github.paged(path, **params):
            if (item.get("user") or {}).get("login") != login:
                continue
            posted = item.get(stamp)
            if posted and datetime.fromisoformat(posted) > moment:
                return True
    return False


def _waiting_state(github: GitHub, pr: JsonObject) -> tuple[bool, str]:
    """Report whether a PR is waiting on its author, and the reason."""
    if pr["isDraft"]:
        return False, "draft"
    if pr["reviewDecision"] != "CHANGES_REQUESTED":
        return False, "no changes requested"

    number = pr["number"]
    reviews = github.graphql_nodes(
        ACTIVE_REVIEWS_QUERY, ("pullRequest", "latestOpinionatedReviews"), number=number
    )
    requests = [review for review in reviews if review["state"] == "CHANGES_REQUESTED"]
    if not requests:
        return False, "no active maintainer change request"

    # A review records the commit it was written against, which dates the request
    # without reading timeline order or treating commit dates as push times.
    latest = max(requests, key=lambda review: review["submittedAt"])
    reviewed = (latest["commit"] or {}).get("oid")
    if reviewed and _author_pushed(github, pr, reviewed):
        return False, "author pushed after the change request"
    if _author_posted(github, number, pr["author"]["login"], latest["submittedAt"]):
        return False, "author replied after the change request"
    return True, "author has not replied"


def _label_change(
    waiting: bool, labels: set[str], waiting_label: str, stale_label: str
) -> tuple[list[str], list[str]]:
    """Return the labels to add and to remove so the PR matches its review state."""
    if waiting:
        return [waiting_label] if waiting_label not in labels else [], []
    # Once the waiting label comes off, actions/stale skips the PR.
    return [], [label for label in (waiting_label, stale_label) if label in labels]


def sync_waiting_on_author(
    github: GitHub,
    *,
    waiting_label: str = "status:waiting-on-author",
    stale_label: str = "status:stale",
    exempt: frozenset[str] = frozenset(),
    dry_run: bool = False,
) -> None:
    """Reconcile waiting and stale labels on open PRs and report the changes."""
    prs = list(github.graphql_nodes(OPEN_PRS_QUERY, ("pullRequests",)))
    rows = []
    failures = 0
    for pr in prs:
        labels = {label["name"] for label in pr["labels"]["nodes"]}
        if not pr["author"] or labels & exempt:
            continue

        number = pr["number"]
        try:
            waiting, why = _waiting_state(github, pr)
            add, remove = _label_change(waiting, labels, waiting_label, stale_label)
            if not (add or remove):
                continue
            action = f"add {', '.join(add)}" if add else f"remove {', '.join(remove)}"
            if not dry_run:
                for label in add:
                    github.add_label(number, label)
                for label in remove:
                    github.remove_label(number, label)
        except Exception as error:
            # One unreachable PR must not stop the others from being triaged.
            failures += 1
            action, why = "failed", repr(error)

        print(f"{action} on #{number}: {why}")
        rows.append((f"#{number}", action, why))

    print(f"Scanned {len(prs)} open PRs, {len(rows) - failures} label change(s).")
    write_summary(
        "Waiting-on-author sync (dry run)" if dry_run else "Waiting-on-author sync",
        f"Scanned **{len(prs)}** open PRs.",
        ("PR", "Action", "Why"),
        rows,
        "No label changes needed.",
    )
    if failures:
        raise SystemExit(f"{failures} PR(s) could not be synced.")


def main() -> None:
    env = os.environ
    sync_waiting_on_author(
        GitHub(env["GITHUB_REPOSITORY"]),
        waiting_label=env.get("WAITING_LABEL") or "status:waiting-on-author",
        stale_label=env.get("STALE_LABEL") or "status:stale",
        exempt=frozenset(
            filter(None, map(str.strip, env.get("EXEMPT_LABELS", "").split(",")))
        ),
        dry_run=env.get("DRY_RUN") == "true",
    )


if __name__ == "__main__":
    main()
