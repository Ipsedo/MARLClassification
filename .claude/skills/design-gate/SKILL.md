---
name: design-gate
description: About to write Python that adds, removes or changes a public element (method, constructor, parameter, attribute, free function, default argument, dataclass or config field) of a class or function referenced by two or more other modules, or that creates a type meant to be shared — in src/marl_classification. Any doubt that a change is right as OOP, functional or modular design; tempted by a getter, a setter, a flag or one more parameter; the developer asks for a design, a refactor or an API (« ajoute une méthode », « passe-lui X », « refactor », « comment exposer », « où mettre ça »).
---

# Design gate

## Doctrine

- Tell, don't ask.
- Constructor injection: collaborators by the constructor, operands by the parameters.
- No usage leak.
- Minimal signatures.
- The best design, never the smallest diff.
- The developer decides the shared surface. Approval does not propagate.
- Doubt is a question to the developer.

Reference, read in full first: `doctrine.md` beside this file — vocabulary, what each invariant
means in this codebase, frozen contracts, judgement criteria, decision procedure.

## Measure the surface

For every class or free function the change would touch or create:

```shell
grep -rn --include='*.py' -w '<ClassOrFunction>' src/ tests/ notebooks/
```

Count the distinct modules other than the owner's (tests and notebooks excluded): ≥ 2 ⟹ shared
surface; a new type meant for ≥ 2 places too. Tests count for the blast radius, not for deciding
whether the surface is shared. List the siblings (the datasets, the feature extractors, the
network modules, the meters) that mirror the type: their symmetry is part of the question.

## Gate

| change | gate |
|---|---|
| touches or creates a shared surface | stop, ask before any code |
| any doubt under the doctrine, shared surface or not | ask |
| another shared surface or a deviation found while implementing a validated design | stop, ask again |
| stays inside one class's private part or one module's private functions, alters neither contract nor intended behaviour | free |

## Design

Follow the decision procedure of `doctrine.md`. Before any question, write for yourself:

- the need, one sentence, in domain terms;
- the owner of the state or knowledge involved;
- each surviving design with its **exact signatures** (`def` / `class` lines with their type
  annotations, as they would appear in the module) and the call sites it rewrites;
- the invariant that killed each discarded design.

Only violating designs found ⟹ the question says so; none is presented as acceptable.

## Ask

`AskUserQuestion`, in French:

- one question per independent choice; the answer validates that signature only;
- 2–3 options, recommended first; label = the design's name; description = why, and its cost
  (files, call sites, siblings to realign);
- `preview` = the proposed diff as signatures, verbatim: module, signature added / changed /
  removed, who implements it, who calls it. A one-sentence description is not a proposal;
- the question text stands alone: the class, the need, what exists;
- a choice about collaboration between several classes ⟹ its class/collaboration diagram in the
  chat first: who owns, who is injected into whom, dependency direction.

## Implement

- The validated signature, character for character.
- Siblings realigned only if that was part of the validated design.
- Finish with skill `final-check`.

## Self-review

Re-read the diff as the developer would:

- Tell, don't ask: a property or `get_*` introduced, an accessor whose caller computes on the
  result?
- Constructor injection: a parameter every call site passes identically, or threaded through?
- No usage leak: a member that dies if one caller is deleted?
- Minimal signatures: a new `bool`, default argument, `Optional`, `if mode:`?
- Judgement criteria: a mutated argument, widened ownership, upward import, forwarding-only
  layer?

One "yes" ⟹ not done: fix within the validated design, or ask.

Rationale: φsystems-of-compensations, φtransmission-belt, φattractors
