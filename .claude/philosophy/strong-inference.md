# Strong inference

**Thesis.** Every claim about the agent is a hypothesis, worth exactly the measurement that could refute it. Rival hypotheses are held together, and the next test is the cheapest one whose outcome differs between them.

## Refutation

A claim says what would contradict it (Popper): the prediction if true and the prediction if false are written before the measurement, with the noise floor that separates them. A claim that no outcome can contradict is not a proposal.

A lone hypothesis collects its own confirmations; Chamberlin's remedy is multiple working hypotheses, so that none gets the author's affection. Platt's strong inference adds the choice of experiment: among possible tests, run the one for which the rivals predict different results. A test every rival passes teaches nothing, whatever it costs.

## Cheapest refuting test first

```
 seconds   algebra on existing exports   ┐
           offline reading               │ indicators:
           probe on a checkpoint         │ they can refute,
           disposable smoke run          │ they do not crown
           tactical training             ┘
           held-out evaluation           ┐ the objective:
 days      the fixed test set            ┘ only these judge a run
```

The loops are nested: an outer one is entered when the inner ones can no longer separate the hypotheses, not before. Most ideas die in the first three, at no training cost.

## Trusting the instrument

- **Known-answer test.** A new instrument is first run where the answer is known (a positive and a negative control). An instrument that has never been seen to detect the effect cannot report its absence.
- **Power before launch** (Cohen). The smallest effect that matters is compared to the noise floor and the sample size beforehand. A null from an underpowered test is not evidence of no effect; it is a test not yet run.

## Attribution

- **One variable against a clean reference.** Two differences between the compared conditions are a confound: the effect exists and belongs to no one. A reference is clean when it differs by the variable alone, code and binary included.
- **The removal test.** A change is a remedy only if, pushed to its limit value, the symptom vanishes; then at the proposed value it is checked again. If the limit leaves the symptom, the knob is not the cause, and moving it is a compensation (φsystems-of-compensations).

## Proxies and the objective

When a measure becomes a target, it stops measuring (Goodhart). Metrics produced under training rules are optimised by training; they are indicators. The objective is generalisation: a run is good, better or improved only on held-out data it was never trained or selected on, and a validation score used to pick a checkpoint is itself a prediction of the test verdict.

## Nothing found is a result

A refutation, a null with adequate power, a lead that died in the first loop: each is recorded with its conditions (φexperiment-memory). Unrecorded, they are the file drawer (Rosenthal), and the experiment gets run again.

## Related

- The knob moved until the symptom moves: φsystems-of-compensations.
- Where results are kept and how they are consulted: φexperiment-memory.
- Who supplies the hypotheses: φtransmission-belt.
- Why a refuted lead is not kept in loaded text: φattractors.
