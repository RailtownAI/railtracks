"""Exercise PR triage using recorded API shapes without writing to GitHub."""

import io
import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from subprocess import CompletedProcess
from unittest.mock import Mock, call, patch

from notify_closed_prs import notify_closed_prs
from sync_waiting_on_author import ACTIVE_REVIEWS_QUERY, sync_waiting_on_author
from triage_github import GitHub, JsonObject

REPOSITORY = "RailtownAI/railtracks"
WAITING = "status:waiting-on-author"
STALE = "status:stale"
REVIEW_TIME = "2026-12-07T12:00:00Z"
HEAD = "4a0f1c9de2b7"
EARLIER_HEAD = "9f3b7e1a0c45"
ACTIVE_REVIEW = {
    "state": "CHANGES_REQUESTED",
    "submittedAt": REVIEW_TIME,
    "commit": {"oid": HEAD},
}
CONTRIBUTOR = {"login": "contributor"}
NOW = datetime.fromisoformat("2026-12-08T12:00:00Z")


def open_pr(
    number: int, *, labels: tuple[str, ...] = (), head: str = HEAD
) -> JsonObject:
    return {
        "number": number,
        "author": CONTRIBUTOR,
        "isDraft": False,
        "reviewDecision": "CHANGES_REQUESTED",
        "headRefOid": head,
        "labels": {"nodes": [{"name": label} for label in labels]},
    }


def commit(sha: str, login: str = "contributor", parents: int = 1) -> JsonObject:
    return {"sha": sha, "parents": [{}] * parents, "author": {"login": login}}


def mock_sync(
    *,
    labels: tuple[str, ...] = (),
    reviews: tuple[JsonObject, ...] = (ACTIVE_REVIEW,),
    pages: dict[str, tuple[JsonObject, ...]] | None = None,
    pushed: tuple[JsonObject, ...] = (),
    head: str = HEAD,
) -> Mock:
    by_path = pages or {}
    github = Mock(spec=GitHub)
    github.graphql_nodes.side_effect = (
        iter([open_pr(1, labels=labels, head=head)]),
        iter(reviews),
    )
    github.paged.side_effect = lambda path, **_: iter(by_path.get(path, ()))
    github.compare.side_effect = lambda *_: iter(pushed)
    return github


def linked_issue(
    number: int, repository: str = REPOSITORY, other_prs: tuple[JsonObject, ...] = ()
) -> JsonObject:
    return {
        "number": number,
        "repository": {"nameWithOwner": repository},
        "state": "OPEN",
        "labels": {"nodes": [{"name": "help wanted"}]},
        "closedByPullRequestsReferences": {"nodes": other_prs},
    }


def closed_pr(
    number: int, closed_at: str, issue: JsonObject, *, updated_at: str | None = None
) -> JsonObject:
    return {
        "number": number,
        "closedAt": closed_at,
        "updatedAt": updated_at or closed_at,
        "merged": False,
        "closingIssuesReferences": {"nodes": [issue]},
    }


def mock_notifier(*prs: JsonObject) -> Mock:
    github = Mock(spec=GitHub, repository=REPOSITORY)
    github.graphql_nodes.side_effect = lambda *args: iter(prs)
    github.paged.return_value = iter(())
    return github


class TriageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict("os.environ", {"GITHUB_STEP_SUMMARY": ""}))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_review_thread_reply_clears_both_labels(self) -> None:
        github = mock_sync(
            labels=(WAITING, STALE),
            pages={
                "pulls/1/comments": (
                    {
                        "user": CONTRIBUTOR,
                        "in_reply_to_id": 123,
                        "created_at": "2026-12-07T12:30:00Z",
                    },
                )
            },
        )

        sync_waiting_on_author(github)

        self.assertEqual(
            github.paged.call_args_list[:2],
            [
                call("issues/1/comments", since=REVIEW_TIME),
                call("pulls/1/comments", since=REVIEW_TIME),
            ],
        )
        self.assertEqual(
            github.remove_label.call_args_list, [call(1, WAITING), call(1, STALE)]
        )

    def test_editing_a_comment_created_before_the_review_is_not_a_reply(self) -> None:
        github = mock_sync(
            pages={
                "issues/1/comments": (
                    {
                        "user": CONTRIBUTOR,
                        "created_at": "2026-12-07T11:00:00Z",
                        "updated_at": "2026-12-07T12:30:00Z",
                    },
                )
            }
        )

        sync_waiting_on_author(github)

        github.add_label.assert_called_once_with(1, WAITING)

    def test_an_author_commit_after_the_change_request_clears_both_labels(self) -> None:
        pushed = commit("c0ffee01")
        github = mock_sync(
            labels=(WAITING, STALE),
            head="c0ffee01",
            pushed=(pushed,),
            pages={"pulls/1/commits": (pushed,)},
        )

        sync_waiting_on_author(github)

        self.assertEqual(
            github.remove_label.call_args_list, [call(1, WAITING), call(1, STALE)]
        )

    def test_a_base_branch_update_leaves_the_pr_waiting(self) -> None:
        # Merging the base branch carries in a commit the author wrote on main.
        merge = commit("merge001", "maintainer", parents=2)
        github = mock_sync(
            head="merge001",
            pushed=(commit("onmain01"), merge),
            pages={"pulls/1/commits": (merge,)},
        )

        sync_waiting_on_author(github)

        github.add_label.assert_called_once_with(1, WAITING)

    def test_a_summary_only_review_by_the_author_counts_as_a_reply(self) -> None:
        github = mock_sync(
            labels=(WAITING,),
            pages={
                "pulls/1/reviews": (
                    {"user": CONTRIBUTOR, "submitted_at": "2026-12-07T12:30:00Z"},
                )
            },
        )

        sync_waiting_on_author(github)

        github.remove_label.assert_called_once_with(1, WAITING)

    def test_an_approval_does_not_clear_another_reviewers_request(self) -> None:
        github = mock_sync(
            reviews=(
                ACTIVE_REVIEW,
                {
                    "state": "APPROVED",
                    "submittedAt": "2026-12-07T13:00:00Z",
                    "commit": {"oid": HEAD},
                },
            )
        )

        sync_waiting_on_author(github)

        github.add_label.assert_called_once_with(1, WAITING)

    def test_no_active_change_request_clears_the_labels(self) -> None:
        github = mock_sync(
            labels=(WAITING,),
            reviews=(
                {
                    "state": "APPROVED",
                    "submittedAt": REVIEW_TIME,
                    "commit": {"oid": HEAD},
                },
            ),
        )

        sync_waiting_on_author(github)

        github.remove_label.assert_called_once_with(1, WAITING)

    def test_one_failing_pr_is_reported_without_stopping_the_others(self) -> None:
        def graphql_nodes(_query: str, path: tuple[str, ...], **variables: int):
            if path == ("pullRequests",):
                return iter([open_pr(1), open_pr(2)])
            if variables["number"] == 1:
                raise RuntimeError("GitHub API request failed")
            return iter([ACTIVE_REVIEW])

        github = Mock(spec=GitHub)
        github.graphql_nodes.side_effect = graphql_nodes
        github.paged.side_effect = lambda *_, **__: iter(())

        with self.assertRaises(SystemExit):
            sync_waiting_on_author(github)

        github.add_label.assert_called_once_with(2, WAITING)

    def test_notifier_skips_issues_in_other_repositories(self) -> None:
        issue = linked_issue(10, "other/repo")
        github = mock_notifier(closed_pr(1, "2026-12-08T10:00:00Z", issue))

        notify_closed_prs(github, now=NOW)

        github.paged.assert_not_called()
        github.create_comment.assert_not_called()

    def test_linked_open_pr_with_matching_number_keeps_issue_claimed(self) -> None:
        issue = linked_issue(10, other_prs=({"state": "OPEN", "number": 1},))
        github = mock_notifier(closed_pr(1, "2026-12-08T10:00:00Z", issue))

        notify_closed_prs(github, now=NOW)

        github.create_comment.assert_not_called()

    def test_notifier_posts_once_for_latest_closure_and_skips_reruns(self) -> None:
        issue = linked_issue(10)
        github = mock_notifier(
            closed_pr(
                1, "2026-12-08T09:00:00Z", issue, updated_at="2026-12-08T11:00:00Z"
            ),
            closed_pr(2, "2026-12-08T10:00:00Z", issue),
        )

        notify_closed_prs(github, now=NOW)
        issue_number, body = github.create_comment.call_args.args
        self.assertEqual(issue_number, 10)
        self.assertIn("<!-- pr-closed-notice:pr-2 -->", body)
        github.paged.return_value = iter([{"body": body}])
        notify_closed_prs(github, now=NOW)

        github.create_comment.assert_called_once()

    def test_dry_run_skips_label_additions_removals_and_comments(self) -> None:
        add = mock_sync()
        shipped = commit(EARLIER_HEAD)
        remove = mock_sync(
            labels=(WAITING, STALE),
            head=EARLIER_HEAD,
            pushed=(shipped,),
            pages={"pulls/1/commits": (shipped,)},
        )
        notify = mock_notifier(closed_pr(1, "2026-12-08T10:00:00Z", linked_issue(10)))

        sync_waiting_on_author(add, dry_run=True)
        sync_waiting_on_author(remove, dry_run=True)
        notify_closed_prs(notify, dry_run=True, now=NOW)

        add.add_label.assert_not_called()
        remove.remove_label.assert_not_called()
        notify.create_comment.assert_not_called()


class GitHubTests(unittest.TestCase):
    @patch("triage_github._gh")
    def test_reviews_are_read_across_pages(self, gh: Mock) -> None:
        def response(nodes: list[JsonObject], cursor: str | None) -> str:
            reviews = {
                "nodes": nodes,
                "pageInfo": {"hasNextPage": cursor is not None, "endCursor": cursor},
            }
            pull_request = {"latestOpinionatedReviews": reviews}
            return json.dumps({"data": {"repository": {"pullRequest": pull_request}}})

        gh.side_effect = [
            response([{"state": "COMMENTED"}], "second-page"),
            response([ACTIVE_REVIEW], None),
        ]

        reviews = list(
            GitHub(REPOSITORY).graphql_nodes(
                ACTIVE_REVIEWS_QUERY,
                ("pullRequest", "latestOpinionatedReviews"),
                number=1,
            )
        )

        self.assertEqual(
            [review["state"] for review in reviews], ["COMMENTED", "CHANGES_REQUESTED"]
        )
        variables = [args.args[1]["variables"] for args in gh.call_args_list]
        self.assertEqual([page["cursor"] for page in variables], [None, "second-page"])

    @patch("triage_github._gh", return_value='[[{"id": 1}], [{"id": 2}]]')
    def test_comment_pages_are_flattened(self, gh: Mock) -> None:
        comments = list(GitHub(REPOSITORY).paged("pulls/1/comments", since=REVIEW_TIME))

        self.assertEqual(comments, [{"id": 1}, {"id": 2}])
        gh.assert_called_once_with(
            [
                f"repos/{REPOSITORY}/pulls/1/comments?per_page=100&since=2026-12-07T12%3A00%3A00Z",
                "--paginate",
                "--slurp",
            ]
        )

    @patch("triage_github.subprocess.run")
    def test_only_a_missing_label_can_be_ignored(self, run: Mock) -> None:
        github = GitHub(REPOSITORY)
        run.return_value = CompletedProcess(
            [], 1, "HTTP/2.0 404 Not Found\n", "missing"
        )
        github.remove_label(1, WAITING)
        self.assertIn("status%3Awaiting-on-author", run.call_args.args[0][2])

        run.return_value = CompletedProcess([], 1, "HTTP/2.0 403 Forbidden\n", "denied")
        with self.assertRaisesRegex(RuntimeError, "denied"):
            github.remove_label(1, WAITING)
