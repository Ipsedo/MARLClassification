# Session state

**Thesis.** A session can die at any moment: killed, cleared, or grown past the point where its output can be trusted. State therefore goes in the shortest-lived store that outlives it, and nothing that matters is held by the conversation alone.

## Three stores

```
 store          lives as long as     holds
 ────────────   ──────────────────   ─────────────────────────────────────────
 conversation   the session          thinking in progress
 work file      one piece of work    what is left to do
 repo           the project          what the work leaves: code, harness, docs, archive
```

The model is crash-only design (Candea & Fox): a process that may be killed at any time keeps no irreplaceable state, and recovery is its ordinary start path. The check is one question: what disappears if the session stops at this line?

*Shortest-lived* matters as much as *outlives*. A store that dies before its content loses it; a store that survives its content turns it into a stale premise for the next reader (φattractors). An uncommitted change sits on disk with the lifetime of the conversation that explains it, which is why a turn does not end on one silently.

## A work file is a backlog

- **What is left, not what was done.** A done line is the past presented in the present tense; a fresh context cannot weigh the two apart, and reads everything as a premise.
- **Distilled at every hand-back.** Each return of control to the developer is a possible end of session. The write replaces instead of appending: finished items go, stale detail goes, the real next step stays.
- **Deleted when done.** What must outlive the work graduates first: code to commits, a working rule to the harness at kaizen (φkaizen), a measured fact to the archive (φexperiment-memory). A finished work file left in place is a list of closed questions that look open.

## History is git's job

How a decision was reached and what it replaced go in the commit message: loaded by nobody, retrievable by anyone. That is what makes "rewrite, never amend" free of loss, and why one change makes one commit: an atomic history can be read, bisected and reverted piece by piece. Documents hold what is true today.

## Written on the developer's request

A plan or a work file is an addition, with a carrying cost and a pull on whoever reads it later. Whether a piece of work will outlive the session is known to the one who manages the sessions. Created unasked, such files are the additive bias applied to documents (φsystems-of-compensations): they multiply, go stale, and get read as premises.

## Related

- The limit that ends a session, and the hand-over: φcontext-economics.
- Why a stale file pulls: φattractors.
- The one log kept on purpose, and why it is not a work file: φexperiment-memory.
- Where a working rule graduates to: φkaizen.
