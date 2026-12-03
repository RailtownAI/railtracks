#!/bin/bash

# Opens the "E2E tests failing on main" issue, or comments on it if it's already open.
# Needs GH_TOKEN, GITHUB_REPOSITORY and RUN_URL; run by .github/workflows/e2e.yaml.

set -euo pipefail

TITLE="E2E tests failing on main"

existing=$(gh issue list --repo "$GITHUB_REPOSITORY" --state open --author "app/github-actions" \
  --search "\"$TITLE\" in:title" --json number --jq '.[0].number // empty')

if [ -n "$existing" ]; then
  gh issue comment "$existing" --repo "$GITHUB_REPOSITORY" --body "Failed again: $RUN_URL"
else
  gh issue create --repo "$GITHUB_REPOSITORY" --title "$TITLE" \
    --body "The E2E workflow failed on main: $RUN_URL"
fi
