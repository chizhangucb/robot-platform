# One operation logic, two interfaces

Agents and people are equal users. Every operation lives once, behind the API, and is exposed two ways: the `rplat` command line and API for agents, and the web app for people. Neither interface holds logic of its own, so an agent and a person doing the same thing hit the same checks, permissions and records.

## Consequences

- The web app is plain and working. Care goes to the screens used standing at a station: collect, take over, label.
- Every `rplat` command can print machine-readable output.
