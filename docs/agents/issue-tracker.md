# Issue tracker: GitHub

Issues and specs live in GitHub Issues for `DonaldPG/PyTAAADL`. Use the `gh` CLI from the repository root.

## Conventions

- Create: `gh issue create --title "..." --body "..."`. Use a heredoc for multiline bodies.
- Read: `gh issue view <number> --json number,title,body,labels,comments`.
- List: `gh issue list --state open --json number,title,body,labels,comments` with appropriate filters.
- Sub-issues: `gh issue create --parent <parent> ...` or `gh issue edit <parent> --add-sub-issue <child>` (gh 2.94+). If unavailable, add `Part of #<parent>` to the child body.
- Blocking: use native issue dependencies via `gh issue create --blocked-by <n>,<n> ...` or `gh issue edit <child> --add-blocked-by <blocker>` (gh 2.94+). If unavailable, add `Blocked by: #<n>, #<n>` to the child body. A ticket is unblocked when every blocker is closed.
- Count open blockers: `gh api repos/{owner}/{repo}/issues/<n> --jq .issue_dependencies_summary.blocked_by`.
- Comment: `gh issue comment <number> --body "..."`.
- Labels: `gh issue edit <number> --add-label "..."` or `--remove-label "..."`.
- Close: post an explanation with `gh issue comment`, then run `gh issue close <number>`.

Before the first issue creation in a session, verify the target with `gh repo view --json nameWithOwner`; confirm with the user if it is not their repo.

## Pull requests as a triage surface

**PRs as a request surface: no.** Set to `yes` if external PRs should enter the triage queue. When enabled, use `gh pr view`, `gh pr diff`, `gh pr comment`, `gh pr edit`, and `gh pr close` for the equivalent PR operations. Resolve a bare number as a PR or issue before acting.

## Skill operations

- Publish to the issue tracker: create a GitHub issue.
- Fetch the relevant ticket: read the issue and comments.
- Wayfinding: use a `wayfinder:map` issue and child sub-issues labeled `wayfinder:<type>`. If sub-issues are unavailable, list children in the map and put `Part of #<map>` in each child. Claim a ticket with `gh issue edit <n> --add-assignee @me`; resolve it by commenting, closing it, and adding a context pointer to the map’s decisions.
