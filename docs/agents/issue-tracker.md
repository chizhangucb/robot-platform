# Issue tracker: Linear

Tickets and specs for this repo live in Linear, through the `ticket-flow` skill. Specs are written with the `plan` skill. The rules are in `ticket-flow`; this file holds what is specific to this repo.

- Workspace `chi-personal-space`, team **Agent fleet** (key `CHI`), project **Robot Platform**: https://linear.app/chi-personal-space/project/robot-platform-0d015404028e
- Use the Linear tools your session has. A session with no Linear access reports to its launcher, which writes the ticket.
- The spec is one parent ticket titled `Spec: rplat v0 to v2, sim-proven`. Every PR in `docs/build-plan.md` is a sub-issue of it, titled with its plan code (for example `A07 Teleop and collect`).
- One ticket, one PR. The ticket body is the brief and wins over `docs/build-plan.md` if they differ. The plan keeps the order of work and the rules for every PR.
- The PR body names the ticket id. The branch name carries it too.
- A review finding that does not block the merge becomes a new ticket in this project: labels `review` plus `Bug` or `Feature`, related to the ticket whose PR raised it.

## When a skill says "publish to the issue tracker"

Create a Linear ticket in this project, in the shape from the `ticket-flow` templates.

## When a skill says "fetch the relevant ticket"

Read the Linear ticket by its id (`CHI-123`), with its comments.

## Parent, children and blocking

- Parent and child: Linear sub-issues.
- Blocking: Linear "blocked by" relations. A ticket is unblocked when every blocker is Done.
- Claim: assign yourself and move to In Progress, then read the ticket back to confirm you hold it.
