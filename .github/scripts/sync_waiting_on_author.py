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
        nodes { id state submittedAt }
      }
    }
  }
}
"""

TIMELINE_QUERY = """
query($owner: String!, $repo: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      timelineItems(
        last: 100
        before: $cursor
        itemTypes: [
          PULL_REQUEST_COMMIT
          HEAD_REF_FORCE_PUSHED_EVENT
          ISSUE_COMMENT
          PULL_REQUEST_REVIEW
        ]
      ) {
        pageInfo { hasPreviousPage startCursor }
        nodes {
          ... on PullRequestCommit {
            commit {
              author { user { login } }
              committer { user { login } }
            }
          }
          ... on HeadRefForcePushedEvent { actor { login } }
          ... on IssueComment { author { login } }
          ... on PullRequestReview { id author { login } }
        }
      }
    }
  }
}
"""


def _is_author_event(item: JsonObject, login: str) -> bool:
    commit = item.get("commit") or {}
    accounts = (
        item.get("author"),
        item.get("actor"),
        (commit.get("author") or {}).get("user"),
        (commit.get("committer") or {}).get("user"),
    )
    return any(account and account["login"] == login for account in accounts)


def _waiting_state(github: GitHub, pr: JsonObject) -> tuple[bool, str]:
    if pr["isDraft"]:
        return False, "draft"
    if pr["reviewDecision"] != "CHANGES_REQUESTED":
        return False, "no changes requested"

    number = pr["number"]
    login = pr["author"]["login"]
    reviews = github.graphql_nodes(
        ACTIVE_REVIEWS_QUERY, ("pullRequest", "latestOpinionatedReviews"), number=number
    )
    requests = {
        review["id"]: review["submittedAt"]
        for review in reviews
        if review["state"] == "CHANGES_REQUESTED"
    }
    if not requests:
        return False, "no active maintainer change request"

    # Timeline order puts commits in push order even when their dates are older.
    for item in github.graphql_nodes(
        TIMELINE_QUERY, ("pullRequest", "timelineItems"), reverse=True, number=number
    ):
        if item.get("id") in requests:
            submitted_at = requests[item["id"]]
            break
        if _is_author_event(item, login):
            return False, "no unanswered maintainer change request"
    else:
        return False, "no unanswered maintainer change request"

    # Standalone review replies do not appear as separate timeline events.
    review_time = datetime.fromisoformat(submitted_at)
    comments = github.comments(f"pulls/{number}", since=submitted_at)
    for comment in comments:
        if (comment.get("user") or {}).get("login") == login and (
            datetime.fromisoformat(comment["created_at"]) > review_time
        ):
            return False, "no unanswered maintainer change request"
    return True, "author has not replied"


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
    for pr in prs:
        labels = {label["name"] for label in pr["labels"]["nodes"]}
        if not pr["author"] or labels & exempt:
            continue

        number = pr["number"]
        waiting, why = _waiting_state(github, pr)
        if waiting and waiting_label not in labels:
            action = f"add {waiting_label}"
            if not dry_run:
                github.add_label(number, waiting_label)
        elif not waiting:
            # Once the waiting label comes off, actions/stale skips the PR.
            remove = [
                label for label in (waiting_label, stale_label) if label in labels
            ]
            if not remove:
                continue
            action = f"remove {', '.join(remove)}"
            if not dry_run:
                for label in remove:
                    github.remove_label(number, label)
        else:
            continue

        print(f"{action} on #{number}: {why}")
        rows.append((f"#{number}", action, why))

    print(f"Scanned {len(prs)} open PRs, {len(rows)} label change(s).")
    write_summary(
        "Waiting-on-author sync (dry run)" if dry_run else "Waiting-on-author sync",
        f"Scanned **{len(prs)}** open PRs.",
        ("PR", "Action", "Why"),
        rows,
        "No label changes needed.",
    )


def main() -> None:
    env = os.environ
    sync_waiting_on_author(
        GitHub(env["GITHUB_REPOSITORY"]),
        waiting_label=env.get("WAITING_LABEL") or "status:waiting-on-author",
        stale_label=env.get("STALE_LABEL", "status:stale"),
        exempt=frozenset(
            filter(None, map(str.strip, env.get("EXEMPT_LABELS", "").split(",")))
        ),
        dry_run=env.get("DRY_RUN") == "true",
    )


if __name__ == "__main__":
    main()
