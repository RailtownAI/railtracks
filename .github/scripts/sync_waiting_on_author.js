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
          timelineItems(
            last: 100
            itemTypes: [
              PULL_REQUEST_COMMIT
              HEAD_REF_FORCE_PUSHED_EVENT
              ISSUE_COMMENT
              PULL_REQUEST_REVIEW
            ]
          ) {
            nodes {
              __typename
              ... on PullRequestCommit {
                commit {
                  author { user { login } }
                  committer { user { login } }
                }
              }
              ... on HeadRefForcePushedEvent { actor { login } }
              ... on IssueComment { author { login } }
              ... on PullRequestReview { author { login } state authorCanPushToRepository }
            }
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

/**
 * Determine label additions/removals for a single open PR.
 * Returns null when the PR is exempt or already in the desired state.
 */
function evaluatePr(pr, { waitingLabel, staleLabel, exempt }) {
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
    const items = pr.timelineItems.nodes;
    // Timeline order is event order, so position alone settles who moved last.
    // Commit dates are not push times and would misread older commits pushed later.
    // Push access identifies a maintainer; authorAssociation cannot, because a
    // private organization member reads as CONTRIBUTOR to the workflow token.
    const lastRequest = items.findLastIndex(
      (i) =>
        i.__typename === "PullRequestReview" &&
        i.state === "CHANGES_REQUESTED" &&
        i.authorCanPushToRepository
    );
    if (lastRequest === -1) {
      why = "review older than the timeline window";
    } else {
      const replied = items
        .slice(lastRequest + 1)
        .some((i) => isAuthorEvent(i, pr.author.login));
      waiting = !replied;
      why = replied ? "author replied after the review" : "author has not replied";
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
      owner: context.repo.owner,
      repo: context.repo.repo,
      cursor,
    });
    prs.push(...repository.pullRequests.nodes);
    if (!repository.pullRequests.pageInfo.hasNextPage) break;
    cursor = repository.pullRequests.pageInfo.endCursor;
  }

  const rows = [];
  for (const pr of prs) {
    const plan = evaluatePr(pr, { waitingLabel, staleLabel, exempt });
    if (!plan) continue;

    const actions = [];
    if (plan.add.length) actions.push(`add ${plan.add.join(", ")}`);
    if (plan.remove.length) actions.push(`remove ${plan.remove.join(", ")}`);
    rows.push([`#${pr.number}`, actions.join("; "), plan.why]);

    if (dryRun) continue;

    const ref = {
      owner: context.repo.owner,
      repo: context.repo.repo,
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

syncWaitingOnAuthor.evaluatePr = evaluatePr;
module.exports = syncWaitingOnAuthor;
