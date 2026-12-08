"use strict";

const OPEN_PRS_QUERY = `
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
`;

const ACTIVE_REVIEWS_QUERY = `
  query($owner: String!, $repo: String!, $number: Int!, $after: String) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $number) {
        latestOpinionatedReviews(first: 100, after: $after, writersOnly: true) {
          pageInfo { hasNextPage endCursor }
          nodes { id state submittedAt }
        }
      }
    }
  }
`;

const TIMELINE_QUERY = `
  query($owner: String!, $repo: String!, $number: Int!, $before: String) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $number) {
        timelineItems(
          last: 100
          before: $before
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
`;

function isAuthorEvent(item, login) {
  if (item.author?.login === login) return true;
  if (item.actor?.login === login) return true;
  if (item.commit?.author?.user?.login === login) return true;
  if (item.commit?.committer?.user?.login === login) return true;
  return false;
}

async function getActiveRequests(github, ref) {
  const requests = new Map();
  let after = null;
  do {
    const { repository } = await github.graphql(ACTIVE_REVIEWS_QUERY, { ...ref, after });
    const { nodes, pageInfo } = repository.pullRequest.latestOpinionatedReviews;
    for (const review of nodes) {
      if (review.state === "CHANGES_REQUESTED") {
        requests.set(review.id, review.submittedAt);
      }
    }
    after = pageInfo.hasNextPage ? pageInfo.endCursor : null;
  } while (after);
  return requests;
}

async function findUnansweredRequest(github, ref, activeRequests, login) {
  let before = null;
  do {
    const { repository } = await github.graphql(TIMELINE_QUERY, { ...ref, before });
    const { nodes, pageInfo } = repository.pullRequest.timelineItems;
    // Timeline order keeps commits in push order even when their dates are older.
    const lastRequest = nodes.findLastIndex((item) => activeRequests.has(item.id));
    if (nodes.slice(lastRequest + 1).some((item) => isAuthorEvent(item, login))) {
      return null;
    }
    if (lastRequest !== -1) return nodes[lastRequest].id;
    before = pageInfo.hasPreviousPage ? pageInfo.startCursor : null;
  } while (before);
  return null;
}

async function hasInlineResponse(github, ref, login, submittedAt) {
  // Standalone review replies do not appear as separate timeline events.
  const reviewTime = Date.parse(submittedAt);
  const comments = await github.paginate(github.rest.pulls.listReviewComments, {
    owner: ref.owner,
    repo: ref.repo,
    pull_number: ref.number,
    since: submittedAt,
    per_page: 100,
  });
  return comments.some(
    (comment) =>
      comment.user?.login === login && Date.parse(comment.created_at) > reviewTime
  );
}

/**
 * Determine label additions/removals for a single open PR.
 * Returns null when the PR is exempt or already in the desired state.
 */
async function evaluatePr(pr, { waitingLabel, staleLabel, exempt }, github, repo) {
  if (!pr.author) return null;

  const names = pr.labels.nodes.map((l) => l.name);
  if (names.some((n) => exempt.has(n))) return null;

  const hasWaiting = names.includes(waitingLabel);
  const hasStale = Boolean(staleLabel) && names.includes(staleLabel);

  let waiting = false;
  let why = "no changes requested";

  if (pr.isDraft) {
    why = "draft";
  } else if (pr.reviewDecision === "CHANGES_REQUESTED") {
    const ref = { ...repo, number: pr.number };
    const activeRequests = await getActiveRequests(github, ref);
    if (activeRequests.size === 0) {
      why = "no active maintainer change request";
    } else {
      const login = pr.author.login;
      const reviewId = await findUnansweredRequest(github, ref, activeRequests, login);
      waiting =
        reviewId !== null &&
        !(await hasInlineResponse(github, ref, login, activeRequests.get(reviewId)));
      why = waiting ? "author has not replied" : "no unanswered maintainer change request";
    }
  }

  const add = [];
  const remove = [];
  if (waiting && !hasWaiting) add.push(waitingLabel);
  if (!waiting && hasWaiting) remove.push(waitingLabel);
  // actions/stale filters by any-of-pr-labels: status:waiting-on-author, so once
  // that label comes off it skips the PR and would otherwise strand status:stale.
  if (!waiting && hasStale) remove.push(staleLabel);

  if (!add.length && !remove.length) return null;
  return { add, remove, why };
}

async function syncWaitingOnAuthor({ github, context, core, env = process.env }) {
  const { repo } = context;
  const waitingLabel = env.WAITING_LABEL || "status:waiting-on-author";
  const staleLabel = env.STALE_LABEL ?? "status:stale";
  const exempt = new Set(
    (env.EXEMPT_LABELS || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
  );
  const dryRun = env.DRY_RUN === "true";

  const prs = [];
  let cursor = null;
  for (;;) {
    const { repository } = await github.graphql(OPEN_PRS_QUERY, {
      ...repo,
      cursor,
    });
    prs.push(...repository.pullRequests.nodes);
    if (!repository.pullRequests.pageInfo.hasNextPage) break;
    cursor = repository.pullRequests.pageInfo.endCursor;
  }

  const rows = [];
  for (const pr of prs) {
    const plan = await evaluatePr(pr, { waitingLabel, staleLabel, exempt }, github, repo);
    if (!plan) continue;

    const actions = [];
    if (plan.add.length) actions.push(`add ${plan.add.join(", ")}`);
    if (plan.remove.length) actions.push(`remove ${plan.remove.join(", ")}`);
    rows.push([`#${pr.number}`, actions.join("; "), plan.why]);

    if (dryRun) continue;

    const ref = {
      ...repo,
      issue_number: pr.number,
    };
    if (plan.add.length) {
      await github.rest.issues.addLabels({ ...ref, labels: plan.add });
    }
    for (const name of plan.remove) {
      try {
        await github.rest.issues.removeLabel({ ...ref, name });
      } catch (err) {
        if (err.status !== 404) throw err;
      }
    }
  }

  for (const [pr, action, why] of rows) {
    core.info(`${action} on ${pr}: ${why}`);
  }
  core.info(`Scanned ${prs.length} open PRs, ${rows.length} label change(s).`);

  const summary = core.summary
    .addHeading(dryRun ? "Waiting-on-author sync (dry run)" : "Waiting-on-author sync", 3)
    .addRaw(`Scanned **${prs.length}** open PRs.\n\n`);
  if (rows.length) {
    summary.addTable([
      [
        { data: "PR", header: true },
        { data: "Action", header: true },
        { data: "Why", header: true },
      ],
      ...rows,
    ]);
  } else {
    summary.addRaw("No label changes needed.\n");
  }
  await summary.write();

  return { scanned: prs.length, changes: rows };
}

module.exports = syncWaitingOnAuthor;
