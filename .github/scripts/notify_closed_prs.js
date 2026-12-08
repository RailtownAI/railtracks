"use strict";

const CLOSED_PRS_QUERY = `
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
              state
              labels(first: 20) { nodes { name } }
              closedByPullRequestsReferences(first: 20, includeClosedPrs: false) {
                nodes { number state }
              }
            }
          }
        }
      }
    }
  }
`;

function noticeMarker(prNumber) {
  return `<!-- pr-closed-notice:pr-${prNumber} -->`;
}

/**
 * Return linked issue numbers that should be notified when a PR closes unmerged.
 */
function eligibleIssuesForPr(pr, { trackingLabel, helpWantedLabel }) {
  const issues = [];
  for (const issue of pr.closingIssuesReferences.nodes) {
    if (issue.state !== "OPEN") continue;

    const labels = issue.labels.nodes.map((l) => l.name.toLowerCase());
    if (labels.includes(trackingLabel)) continue;

    // CONTRIBUTING.md opens only `help wanted` issues to community PRs, so the
    // rest are untriaged or maintainer-owned and are not free to claim.
    if (!labels.includes(helpWantedLabel)) continue;

    const otherOpenPr = issue.closedByPullRequestsReferences.nodes.some(
      (other) => other.number !== pr.number && other.state === "OPEN"
    );
    if (otherOpenPr) continue;

    issues.push(issue.number);
  }
  return issues;
}

async function notifyClosedPrs({
  github,
  context,
  core,
  env = process.env,
  nowMs = Date.now(),
}) {
  const trackingLabel = (env.TRACKING_LABEL || "kind:tracking").toLowerCase();
  const helpWantedLabel = (env.HELP_WANTED_LABEL || "help wanted").toLowerCase();
  const lookbackHours = Number(env.LOOKBACK_HOURS || "48");
  if (!Number.isFinite(lookbackHours) || lookbackHours <= 0) {
    throw new Error(`Invalid LOOKBACK_HOURS: ${env.LOOKBACK_HOURS}`);
  }
  const dryRun = env.DRY_RUN === "true";
  const cutoffMs = nowMs - lookbackHours * 60 * 60 * 1000;

  const recentClosed = [];
  let cursor = null;
  for (;;) {
    const { repository } = await github.graphql(CLOSED_PRS_QUERY, {
      owner: context.repo.owner,
      repo: context.repo.repo,
      cursor,
    });
    const { nodes, pageInfo } = repository.pullRequests;
    let reachedCutoff = false;
    for (const pr of nodes) {
      if (Date.parse(pr.updatedAt) < cutoffMs) {
        reachedCutoff = true;
        break;
      }
      if (pr.merged) continue;
      if (!pr.closedAt || Date.parse(pr.closedAt) < cutoffMs) continue;
      recentClosed.push(pr);
    }
    if (reachedCutoff || !pageInfo.hasNextPage) break;
    cursor = pageInfo.endCursor;
  }

  const contributing = `https://github.com/${context.repo.owner}/${context.repo.repo}/blob/main/CONTRIBUTING.md#claiming-an-issue`;
  const commentsByIssue = new Map();
  const rows = [];

  for (const pr of recentClosed) {
    const marker = noticeMarker(pr.number);
    const issueNumbers = eligibleIssuesForPr(pr, { trackingLabel, helpWantedLabel });

    for (const issueNumber of issueNumbers) {
      let comments = commentsByIssue.get(issueNumber);
      if (!comments) {
        comments = await github.paginate(github.rest.issues.listComments, {
          owner: context.repo.owner,
          repo: context.repo.repo,
          issue_number: issueNumber,
          per_page: 100,
        });
        commentsByIssue.set(issueNumber, comments);
      }

      if (comments.some((c) => c.body && c.body.includes(marker))) continue;

      rows.push([`#${pr.number}`, `#${issueNumber}`, dryRun ? "would comment" : "commented"]);
      if (dryRun) continue;

      const body = [
        marker,
        `PR #${pr.number} was closed without merging, so this issue is open again for anyone to pick up.`,
        "",
        `See [CONTRIBUTING.md](${contributing}) for how to claim it.`,
      ].join("\n");

      await github.rest.issues.createComment({
        owner: context.repo.owner,
        repo: context.repo.repo,
        issue_number: issueNumber,
        body,
      });
      comments.push({ body });
    }
  }

  for (const [pr, issue, action] of rows) {
    core.info(`${action} on ${issue} for closed ${pr}.`);
  }
  core.info(
    `Scanned ${recentClosed.length} unmerged PR(s) closed in the last ${lookbackHours}h, ${rows.length} notice(s).`
  );

  const summary = core.summary
    .addHeading(
      dryRun ? "Closed-PR issue notices (dry run)" : "Closed-PR issue notices",
      3
    )
    .addRaw(
      `Scanned **${recentClosed.length}** unmerged PR(s) closed in the last **${lookbackHours}h**.\n\n`
    );
  if (rows.length) {
    summary.addTable([
      [
        { data: "Closed PR", header: true },
        { data: "Issue", header: true },
        { data: "Action", header: true },
      ],
      ...rows,
    ]);
  } else {
    summary.addRaw("No issues needed a notice.\n");
  }
  await summary.write();

  return { scanned: recentClosed.length, notices: rows };
}

notifyClosedPrs.eligibleIssuesForPr = eligibleIssuesForPr;
notifyClosedPrs.noticeMarker = noticeMarker;
module.exports = notifyClosedPrs;
