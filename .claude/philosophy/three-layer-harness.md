# The three-layer harness

**Thesis.** A harness holds three kinds of text with three lifecycles: know-how (what worked in the usual case), doctrine (what must stay true when the usual case stops applying) and philosophy (why). Kept apart, each can change at its own pace without dragging the others.

## The layers

| layer | answers | lives in | loaded | changes |
|---|---|---|---|---|
| know-how | how, in the usual case | the body of rules and skills | at work | often: a session, a model, a tool |
| doctrine | what must always hold | a few lines heading a rule or a skill; `CLAUDE.md` | at work | rarely, at kaizen only |
| philosophy | why | `.claude/philosophy/` | kaizen only | when the understanding of the activity changes |

Cases are Pareto-distributed. Know-how codifies the head; in the tail the agent improvises, and doctrine is the boundary it improvises within. Steps written for the tail never finish being written, and the next case is still outside them. The structure is that of Lakatos's research programmes: a hard core not attacked from inside, a protective belt that absorbs anomalies. Reasons are split from decisions because their readers and lifetimes differ (design rationale, Rittel & Kunz).

## The shape of a rule or a skill

```
 doctrine       a few maxims          hold in every case; identifiable at a glance
 know-how       the usual case        steps and heuristics; left on the doctrine's word
 Rationale: φ…  a pointer             the reasons stay out of the loaded file
```

- A doctrine line is a maxim: a field's saying when one exists, a coined one otherwise (φattractors). A line with a condition or a sequence in it is know-how.
- A know-how step says what it is for, so that the agent can tell when it has stopped applying.
- The pointer is what makes a later fix testable: the line is confronted with its reason (φkaizen).

## Deterministic what can and should be

Prose asks; a script guarantees. An instruction to "always" do something a program could do or check hands a guarantee to a sampler. *Can*: no judgment is needed. *Should*: the guarantee matters and the step recurs enough to pay for the script. Then it is a script, a hook or an instrument, and the prose line is deleted.

## Usual misplacements

- A rule that needs explaining to be applied: it is a skill.
- A procedure in always-on text: paid by every session, used by few (φcontext-economics).
- A reason, a history or an incident inside a loaded file: it belongs here, or in git.
- A fact about a run or an experiment inside a rule: it belongs to the archive (φexperiment-memory).
- A step-shaped line under a doctrine heading: it will be obeyed in the tail, where it does not hold.
- A recurring, checkable step left to prose.

## Related

- How feedback picks its layer: φkaizen.
- Why loading decides the placement: φcontext-economics.
- Why doctrine is a few terms and sayings: φattractors.
