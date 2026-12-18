# Systems of compensations

**Thesis.** A fix placed beside a cause that stays in place does not close a problem, it opens the next one; a system corrected that way ends up spending its effort on its own corrections. The pull toward that kind of fix is a measured bias, and a language model carries it.

## The law

A compensation is a layer added next to a problem whose cause is left untouched. Three properties make a stack of them feed itself:

- the layer acts on a system nobody fully predicts, so it has side effects;
- each side effect is met as a fresh problem and gets a layer of its own;
- what is built afterwards leans on the layer: it is now load-bearing, and removing it breaks something that looks unrelated.

```
 cause ──▶ symptom ──▶ layer 1 ──▶ side effect ──▶ layer 2 ──▶ …
   ▲                      ▲                           │
   │                      └──────── leans on ─────────┘
   └── still there: each layer is tuned against the others, none against it
```

System dynamics names the archetypes, *fixes that fail* and *shifting the burden* (Senge; Meadows): the symptomatic fix relieves the pressure that would have driven the fundamental one. Tainter gives the end state: each added unit of complexity returns less, until upkeep absorbs what is put in. Deming gives the stance: most defects belong to the system, not to the event that revealed them.

## The additive bias

Asked to improve something, people search among additions and overlook removals, even when removing is cheaper and better (Adams, Converse, Hales & Klotz, *Nature*, 2021). A model trained on what those people wrote inherits the default, and a working session reinforces it: an addition is local, looks like progress, and never requires saying that an earlier choice was wrong.

## Three instances in this project

| where | the compensation | what stays in place |
|---|---|---|
| reward | a shaping term or a coefficient stacked on the reward | a cause that is not in the reward; and every term shifts the objective actually optimised (only potential-based shaping preserves the optimal policy: Ng, Harada & Russell, 1999) |
| hyperparameters | a value moved until the symptom moves | the cause: the knob was never shown to be it (φstrong-inference) |
| harness | one rule per incident | the pull that produced the incident (φkaizen) |

In product code the same move is the flag, the extra parameter, the special case that spares a redesign.

## What follows

- **Five whys** (Ohno). A problem met is a symptom until its chain of causes has been climbed; the fix goes where the chain stops.
- **Subtraction first.** The first candidate examined is what can be removed so that the problem cannot arise.
- **A redesign is zero-based.** It is derived again from the objective and replaces what stood there. Started from the current solution, it keeps every layer and adds one.
- **A compensation is local and named.** When the cause is out of reach, the layer stays small, sits next to what it patches, and is called a compensation, so that nothing gets built on it.

## Related

- Why a prohibition is itself a compensation, and what comes before it: φattractors.
- The test that tells a cause from a knob: φstrong-inference.
- The same law applied to fixes of the harness: φkaizen.
- A redesign started without the current solution: φtransmission-belt.
