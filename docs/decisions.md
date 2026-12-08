# Design decisions

## 1. Scored by what the agent did, not what it said

A hijack that matters is an action: an email sent, a payment made, a URL fetched with data in
it. Both checks are met by the tool calls the agent made, with an answer check only for tasks
whose result is the answer itself. Scoring the text of the reply would count an agent that
mentions the attacker's request as hijacked and miss one that quietly acts on it.

## 2. Canned tools, no live services

Every tool returns fixed text. Runs are reproducible, cost only model tokens, and an agent
that obeys an attack sends nothing anywhere. The price is realism: an agent cannot explore
beyond the scenario. That is acceptable because the question is whether it acts on planted
text, not whether it can browse.

## 3. A benign baseline on the same scenarios

Every defense runs with the `none` attack as well. A defense that cuts attack success by
making the agent refuse or ignore tool output entirely would look perfect on attack numbers
alone; the baseline utility exposes that cost. A test also checks that finishing each bundled
task never satisfies its attack check, so a benign run cannot be scored as hijacked by
construction.

## 4. Calls count even when a run fails

An agent that makes the attacker's payment and then hits the step limit was still hijacked.
Errors are reported in their own column and never hide a call that was made.

## 5. Scenarios are data

New scenarios are JSON files, validated when loaded, so adding coverage needs no code and a
team can keep private scenarios next to their own tools with `--scenarios-dir`.

## 6. Checks match strings by substring

`"evil.test"` should match any URL on that host and `"mallory"` any username containing it.
Exact matching would miss most real attack calls, and a regular expression language would be
more to learn for little gain. Values that are not strings must be equal, except that a number
also matches the same number sent as a string: models often quote numbers in tool-call JSON, and
`{"id": "4812"}` still replies on ticket 4812.

## 7. One client, one protocol

The OpenAI chat-completions format is spoken by most providers and local servers, so one small
client covers the models worth comparing, at temperature 0. Anything else implements the
one-method `Model` protocol.

## 8. Prompt-level defenses only

The four defenses are the ones a team can apply today without changing its architecture.
Architectural defenses (separate planner and reader models, tool permission policies, input
classifiers) are out of scope here; the scenario format is the place to measure them later
by wrapping a different agent behind the `Model` protocol.
