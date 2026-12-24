# LangGraph approval agent

A ticket assistant that can **inspect, resolve and reopen** synthetic issues. Reading a ticket takes one request. A write pauses until the same operator approves the exact action, then the graph checks permissions and the ticket revision again.

This is a standalone demonstration. It contains no client records or employer code.

## Try it

Use Python 3.12 in a virtual environment. The default planner is a small command parser, so the complete approval flow works offline without an API key.

```bash
python -m pip install -r requirements.txt
python agent.py 'inspect T-101'
python agent.py 'resolve T-101'
python -m unittest -v
```

Type `yes` at the prompt to approve. Any other input rejects the write. Each CLI run starts with fresh tickets. The approved run prints an audit entry with the actor, ticket, final status and revision.

For natural-language requests, start a local Ollama server with a model that supports structured output. Set `OLLAMA_MODEL` to the name of your installed model:

```bash
python agent.py --model 'Please resolve T-101'
```

The optional planner sends the request and JSON schema to localhost. Review the proposed action carefully. A model can misunderstand intent even when the output matches the schema.

## Where the decision happens

```mermaid
flowchart TD
  A[Request] --> B[Plan and validate]
  B --> C[Check team and role]
  C -->|read or denial| D[Return result]
  C -->|change| E[Pause for review]
  E -->|reject| D
  E -->|approve| F[Check role and revision again]
  F -->|stale| D
  F -->|valid| G[Update and record actor]
```

- The planner can propose only an action and a ticket ID. Identity comes from the caller. Requests that name a different ticket or several tickets fail validation.
- LangGraph checkpoints the review with `interrupt()`. Only `Command(resume=True)` from the matching operator permits a write. The review node can replay without repeating the side effect.
- The revision check handles a subtle race. If another operator closes **and then reopens** a ticket while the first prompt is pending, the old approval still fails.
- Tests exercise the real graph with deterministic proposals, role changes, cross-team reads, rejected approvals, duplicate decisions and stale revisions. They do not measure LLM task accuracy.

## Boundary of the demo

The CLI simulates an authenticated operator. Tickets, audit entries and checkpoints live in one process. A multi-user service would need authenticated sessions, durable checkpoints and a database transaction that commits the conditional update and audit record together.
