# Kaizen

**Thesis.** Kaizen is the session in which feedback from work becomes a change to the harness, made at the lowest layer able to absorb it and tested against the reason of the line it touches.

## Triage

A miss is first classified, because the same symptom calls for three different fixes (layers: φthree-layer-harness).

```
 miss
  │
  ▼
 doctrine violated? ── yes ──▶ compliance: the line's pull, its placement,
  │ no                          or a know-how step pulling against it
  ▼
 doctrine obeyed, outcome bad
  │
  ▼
 know-how wrong? ───── yes ──▶ rewrite the know-how
  │ no
  ▼
 the doctrine goes on trial against its rationale: one of the two changes
```

The first branch is the common one, and its fix never touches what the doctrine says: the line was right and did not pull. The repair is in the wording, the position, or a competing line (φattractors). Rewriting a doctrine that was merely not followed converts a compliance problem into a second one.

## Tampering

A stable process shows variation from chance causes; correcting it on each deviation adds the correction's own variance to the next run. Deming called this tampering, after Shewhart's distinction between chance and assignable causes; his funnel experiment shows the drift growing with every adjustment.

For a harness, the chance causes are what belongs to one flow: this task, this file, this wording of the request. Stop at the first why and the fix is a cast of the incident: a rule about a situation that had one occurrence, which is exactly the layer φsystems-of-compensations describes. The agent that proposes it holds only the session in which the incident happened, so the incident looks like the whole distribution.

What qualifies a miss for a fix is how deep its cause was traced, not how often it was seen. A few whys (Ohno) climb from the incident to an assignable cause: a loaded line, a name, a flow, an absence. That cause is fixed, at the layer triage gave, preferably by rewriting or removing (φcontext-economics). The fix is then replayed against the cases the old line handled correctly: if it now fails them, the correction has overshot.

## A misprompt is not the harness's fault

When the words of the request asked for what was done, and nothing loaded could have told otherwise, the assignable cause is outside the harness. Changing the harness for it is tampering by definition.

## Why the developer invokes it, and never mid-task

- Harness reasoning inside a task spends the task's context and pulls it toward the harness (φcontext-economics, φattractors).
- A fix decided in the heat of the incident is the incident-shaped one.
- Whether a miss is worth a round is a judgment on what recurs across sessions; only the developer has seen more than one.

Feedback is therefore noted as work goes and processed on the developer's word. A kaizen round is also the only moment the files of this folder are opened.

## Related

- The layers a fix can land in: φthree-layer-harness.
- A miss read as a pull: φattractors.
- What incident-shaped fixes accumulate into: φsystems-of-compensations.
