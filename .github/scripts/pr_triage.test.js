"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const notifyClosedPrs = require("./notify_closed_prs.js");
const syncWaitingOnAuthor = require("./sync_waiting_on_author.js");

const context = { repo: { owner: "RailtownAI", repo: "railtracks" } };
const summary = {
  addHeading() { return this; },
  addRaw() { return this; },
  addTable() { return this; },
  async write() {},
};
const core = { info() {}, summary };
const waitingLabel = "status:waiting-on-author";
const staleLabel = "status:stale";
const submittedAt = "2026-12-07T12:00:00Z";
const activeReview = { id: "active", state: "CHANGES_REQUESTED", submittedAt };
const maintainerReview = { id: activeReview.id, author: { login: "maintainer" } };
const contributor = { login: "contributor" };

function connection(nodes) {
  return { nodes, pageInfo: { hasNextPage: false, hasPreviousPage: false } };
}

function mockSync({
  labels = [],
  reviews = [activeReview],
  timeline = { newest: connection([maintainerReview]) },
  comments = [],
} = {}) {
  const added = [];
  const removed = [];
  const listReviewComments = () => {};
  const github = {
    async graphql(query, variables) {
      if (query.includes("pullRequests(states: OPEN")) {
        return { repository: { pullRequests: connection([{
          number: 1,
          author: contributor,
          reviewDecision: "CHANGES_REQUESTED",
          labels: { nodes: labels.map((name) => ({ name })) },
        }]) } };
      }
      const pullRequest = {};
      if (query.includes("latestOpinionatedReviews")) {
        assert.match(query, /writersOnly: true/);
        pullRequest.latestOpinionatedReviews = connection(reviews);
      } else {
        assert.match(query, /timelineItems/);
        pullRequest.timelineItems = timeline[variables.before ?? "newest"];
      }
      return { repository: { pullRequest } };
    },
    async paginate(endpoint, options) {
      assert.equal(endpoint, listReviewComments);
      assert.equal(options.pull_number, 1);
      assert.equal(options.since, submittedAt);
      return comments;
    },
    rest: {
      pulls: { listReviewComments },
      issues: {
        async addLabels({ labels: names }) { added.push(...names); },
        async removeLabel({ name }) { removed.push(name); },
      },
    },
  };
  return { added, removed, run: () => syncWaitingOnAuthor({ github, context, core, env: {} }) };
}

test("a review-thread reply clears both labels", async () => {
  const sync = mockSync({
    labels: [waitingLabel, staleLabel],
    comments: [{ user: contributor, in_reply_to_id: 123, created_at: "2026-12-07T12:30:00Z" }],
  });

  await sync.run();

  assert.deepEqual(sync.removed, [waitingLabel, staleLabel]);
});

test("editing a comment created before the request does not count as a reply", async () => {
  const sync = mockSync({
    comments: [{
      user: contributor,
      created_at: "2026-12-07T11:00:00Z",
      updated_at: "2026-12-07T12:30:00Z",
    }],
  });

  await sync.run();

  assert.deepEqual(sync.added, [waitingLabel]);
});

test("a later approval supersedes the same reviewer's change request", async () => {
  const approval = { id: "approval", state: "APPROVED", submittedAt };
  const sync = mockSync({
    reviews: [activeReview, approval],
    timeline: { newest: connection([
      maintainerReview,
      { author: contributor },
      { id: "historical", author: { login: "other-maintainer" } },
      { id: approval.id, author: { login: "other-maintainer" } },
    ]) },
  });

  await sync.run();

  assert.deepEqual(sync.added, []);
});

test("an outstanding request can be found on an older timeline page", async () => {
  const sync = mockSync({
    timeline: {
      newest: {
        nodes: [{ author: { login: "reviewer" } }],
        pageInfo: { hasPreviousPage: true, startCursor: "older" },
      },
      older: connection([maintainerReview]),
    },
  });

  await sync.run();

  assert.deepEqual(sync.added, [waitingLabel]);
});

const nowMs = Date.parse("2026-12-08T12:00:00Z");

function linkedIssue(number, repository = "RailtownAI/railtracks", otherPrs = []) {
  return {
    number,
    repository: { nameWithOwner: repository },
    state: "OPEN",
    labels: { nodes: [{ name: "help wanted" }] },
    closedByPullRequestsReferences: { nodes: otherPrs },
  };
}

function closedPr(number, closedAt, issues, updatedAt = closedAt) {
  return { number, closedAt, updatedAt, closingIssuesReferences: { nodes: issues } };
}

function mockNotifications(prs) {
  const lookedUp = [];
  const posted = [];
  const github = {
    async graphql() {
      return { repository: { pullRequests: connection(prs) } };
    },
    async paginate(_endpoint, { issue_number }) {
      lookedUp.push(issue_number);
      return posted.filter((comment) => comment.issue_number === issue_number);
    },
    rest: {
      issues: {
        async createComment(comment) { posted.push(comment); },
      },
    },
  };
  return { lookedUp, posted, run: () => notifyClosedPrs({ github, context, core, nowMs, env: {} }) };
}

test("the notifier skips linked issues in other repositories", async () => {
  const notifications = mockNotifications([
    closedPr(1, "2026-12-08T10:00:00Z", [linkedIssue(10, "other/repo")]),
  ]);

  await notifications.run();

  assert.deepEqual(notifications.lookedUp, []);
  assert.deepEqual(notifications.posted, []);
});

test("a linked open PR with the same number still keeps the issue claimed", async () => {
  const issue = linkedIssue(10, "RailtownAI/railtracks", [{ state: "OPEN", number: 1 }]);
  const notifications = mockNotifications([closedPr(1, "2026-12-08T10:00:00Z", [issue])]);

  await notifications.run();

  assert.deepEqual(notifications.posted, []);
});

test("the notifier posts once for the most recent closure and skips it on reruns", async () => {
  const issue = linkedIssue(10);
  const notifications = mockNotifications([
    closedPr(1, "2026-12-08T09:00:00Z", [issue], "2026-12-08T11:00:00Z"),
    closedPr(2, "2026-12-08T10:00:00Z", [issue]),
  ]);

  await notifications.run();
  await notifications.run();

  assert.equal(notifications.posted.length, 1);
  assert.equal(notifications.posted[0].issue_number, 10);
  assert.match(notifications.posted[0].body, /<!-- pr-closed-notice:pr-2 -->/);
});
