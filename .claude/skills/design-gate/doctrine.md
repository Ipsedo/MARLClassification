# Design doctrine

Reference of skill `design-gate` and of the `cleaner` agents. Normative. The developer judges code
on its beauty: object design, functional purity, modular architecture. A change that works but
degrades the design is a rejected change.

## Vocabulary

- **Shared surface**: every public element of a class or free function referenced by two or more
  other modules: public methods and properties, constructors, free functions, dataclass and
  pydantic fields, type aliases, `nn.Module.forward` signatures, abstract methods, default
  arguments. A name with a leading underscore or a name-mangled `__member` is private.
- **Owner**: the class that holds a piece of state. Behaviour over that state belongs to it.
- **Collaborator**: an object a class needs for its whole life. **Operand**: a value a single call
  works on.
- **Usage leak**: anything in a class that exists only because one particular caller needs it
  (visualisation, a test, the training loop, MLflow, one dataset).
- **Patch**: an ad hoc element (flag, default, special case, extra accessor) whose only
  justification is avoiding a redesign.

## Invariants

Non-negotiable. A design that violates one is not an option to present: redesign until none is
violated, or state that no compliant design was found and ask.

### Tell, don't ask

The computation lives in the owner, which exposes the *result* or the *behaviour*. Violation:
the **accessor exporting state** for a caller to compute on.

- Smell: a property or `get_x()` followed, at the call site, by arithmetic or branching on `x`.
- Smell: two callers repeating the same derivation from the same accessor.
- Legitimate: returning a value that *is* the class's product (a network's output, a meter's
  value, a frozen value object handed over whole).
- Test: "would the caller break if the owner changed its internal representation?" Yes ⟹
  violation.

### Constructor injection

A collaborator, or a configuration value stable for the object's life, enters through
`__init__` and is stored as a private member. Method parameters are operands only. Violations:
the **setter called after construction**, the **threaded parameter**, the module-level global.

- Smell: a method parameter that every call site passes with the same value.
- Smell: a parameter threaded through N intermediate signatures to reach its real consumer.
- An `__init__` grown unreadable calls for a cohesive value type (a frozen dataclass or pydantic
  model) grouping what belongs together.

### No usage leak

A class carries nothing that exists for one particular caller. A visualisation-only, test-only,
training-only or MLflow-only need is solved outside the class: a dedicated collaborator, an
abstraction both sides depend on (`Protocol`, `ABC`), a callback injected by the constructor
(as `MetricLogger` in the trainer), a subclass in the caller's module, or a free function over
the existing surface.

- In this codebase: no training-only signal inside `networks`; MLflow is called from the entry
  points only.
- Test: "delete that caller — is this member dead?" Yes ⟹ violation.

### Minimal signatures

A new need is a new type or a new responsibility. Violations: the **mode flag** (boolean or enum
parameter selecting a behaviour), the `Optional` parameter, the default argument added to spare
the existing call sites.

- Smell: `def f(..., with_x: bool = False)`; `if mode:` at the top of a method.
- Smell: a default argument whose value is the "old behaviour".
- Two behaviours ⟹ two named functions, or polymorphism, or a strategy injected by the
  constructor.

## No backward compatibility

A validated feature is permanent: no disable option, no « 0 = off » value, no fallback for an
old `marl.json` or checkpoint. New logic gets its own class instead of being duplicated across
siblings. Old runs are evaluated with a worktree at their commit.

## Judgement criteria

Weigh them; justify in one line each when relevant.

- **Single responsibility**: one reason to change per class. A stateful thing named "And",
  "Manager", "Helper", "Utils" is a warning.
- **Cohesion**: every member is used by most methods. A member used by one method is an operand
  or belongs to another class.
- **Dependency direction**: the order of `CLAUDE.md` § Project, never upward. Inside a
  subpackage, depend on abstractions at boundaries.
- **Composition over inheritance**: inherit only for a genuine substitutable interface (`ABC`,
  `nn.Module`, `Dataset`), never to share code.
- **Immutability**: frozen dataclasses and tuples by default; a value returned, never an argument
  mutated in place for the caller to read.
- **Functional core**: computations (rewards, returns, losses, geometry, metrics) are pure
  functions of their tensors; side effects (I/O, optimiser steps, metric logging) sit at the edge.
- **Explicit ownership**: the module that creates a network or a device placement owns it; no
  hidden global state (`torch` default device, module-level caches).
- **Semantic naming**: a name states what the thing *is* in the domain, not how it is used here.
- **Leanest variant**: every abstraction is justified by a present need. No speculative
  generality, no layer that only forwards.
- **Symmetry**: sibling classes (the datasets, the feature extractors, the meters) keep parallel
  shapes. A change to one sibling's surface is a question about all of them.

## Decision procedure

1. **Locate the need's owner**: the class that holds the state or the knowledge; the change goes
   there. No class owns it ⟹ the missing thing is a type, not a method on a neighbour.
2. **Classify what crosses**: collaborator (constructor) or operand (parameter).
3. **Enumerate designs**, at least two real ones for a shared surface: behaviour moved into the
   owner, new value type, new injected collaborator, new abstraction, free pure function. An
   accessor or one more parameter is a candidate only if it passes the four invariants.
4. **Check the four invariants** on each; discard violators.
5. **Rank the survivors** on the judgement criteria. State the cost: files touched, call sites
   rewritten, siblings to realign. The cheapest diff is never an argument by itself.
6. **Gate**: `SKILL.md` § Gate.

Rationale: φsystems-of-compensations, φattractors
