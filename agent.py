"""A local issue triage agent. Models propose actions. Only the graph can apply them."""
import argparse
import json
import os
import re
import uuid
from threading import Lock
from typing import Literal, TypedDict
from urllib.request import Request, urlopen

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["inspect", "resolve", "reopen"]
    ticket: str = Field(pattern=r"^T-[0-9]{3}$")


class State(TypedDict, total=False):
    request: str
    actor: str
    proposal: dict
    revision: int
    result: str
    approved: bool


def parse(text: str) -> dict:
    """Deterministic planner for local demos and repeatable safety tests."""
    verb, ticket = text.split()
    return {"action": verb.lower(), "ticket": ticket.upper()}


def local_model(text: str) -> dict:
    """Optional Ollama adapter. No credentials or ticket data are sent to the model."""
    body = {
        "model": os.environ["OLLAMA_MODEL"], "stream": False,
        "format": Proposal.model_json_schema(), "options": {"temperature": 0},
        "prompt": "Extract one ticket action as JSON. Use inspect for read requests. "
                  "Return {} for ambiguous requests. Request: " + text,
    }
    request = Request("http://127.0.0.1:11434/api/generate", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        return json.loads(json.load(response)["response"])


class Triage:
    def __init__(self, planner=parse):
        self.planner = planner
        self.lock = Lock()
        self.tickets = {"T-101": ("red", "open", 1), "T-202": ("blue", "open", 1)}
        self.users = {"alex": ("red", True), "sam": ("red", False), "kim": ("blue", True)}
        self.audit = []
        graph = StateGraph(State)
        graph.add_node("plan", self.plan)
        graph.add_node("authorize", self.authorize)
        graph.add_node("review", self.review)
        graph.add_node("commit", self.commit)
        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", lambda s: "authorize" if s.get("proposal") else END)
        graph.add_conditional_edges("authorize", lambda s: "review" if s["result"] == "pending" else END)
        graph.add_edge("review", "commit")
        graph.add_edge("commit", END)
        self.graph = graph.compile(checkpointer=InMemorySaver())

    def plan(self, state):
        try:
            proposal = Proposal.model_validate(self.planner(state["request"]))
        except (ValueError, TypeError, KeyError, OSError):
            return {"result": "invalid"}
        # A model cannot silently substitute another ticket, even within a team.
        ids = re.findall(r"\bT-[0-9]{3}\b", state["request"].upper())
        if ids != [proposal.ticket]:
            return {"result": "invalid"}
        return {"proposal": proposal.model_dump()}

    def authorize(self, state):
        action, ticket = (state["proposal"][k] for k in ("action", "ticket"))
        team, editor = self.users.get(state["actor"], (None, False))
        owner, status, revision = self.tickets.get(ticket, ("", None, 0))
        if team != owner or (action != "inspect" and not editor):
            return {"result": "denied"}
        if action == "inspect":
            return {"result": status}
        target = {"resolve": "resolved", "reopen": "open"}[action]
        return {"result": "unchanged" if status == target else "pending", "revision": revision}

    @staticmethod
    def review(state):
        # LangGraph replays this node on resume. Keep it free of side effects.
        decision = interrupt({**state["proposal"], "revision": state["revision"],
                              "requested_by": state["actor"]})
        return {"approved": decision is True}

    def commit(self, state):
        if not state["approved"]:
            return {"result": "rejected"}
        with self.lock:
            check = self.authorize(state)
            if check["result"] != "pending" or check["revision"] != state["revision"]:
                return {"result": "stale"}
            ticket = state["proposal"]["ticket"]
            status = {"resolve": "resolved", "reopen": "open"}[state["proposal"]["action"]]
            self.tickets[ticket] = (self.tickets[ticket][0], status, state["revision"] + 1)
            self.audit.append((state["actor"], ticket, status, state["revision"] + 1))
        return {"result": status}

    def start(self, actor, request):
        config = {"configurable": {"thread_id": uuid.uuid4().hex}}
        return config, self.graph.invoke({"actor": actor, "request": request}, config)

    def decide(self, config, actor, approve):
        snapshot = self.graph.get_state(config)
        if snapshot.values.get("actor") != actor or snapshot.next != ("review",):
            raise PermissionError("No pending decision for this actor")
        return self.graph.invoke(Command(resume=approve), config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("request")
    parser.add_argument("--model", action="store_true", help="Use local Ollama instead of the parser")
    args = parser.parse_args()
    triage = Triage(local_model if args.model else parse)
    config, state = triage.start("alex", args.request)
    if state.get("__interrupt__"):
        print("Proposed change", state["__interrupt__"][0].value)
        state = triage.decide(config, "alex", input("Type yes to apply: ").strip() == "yes")
    print(json.dumps({"result": state["result"], "writes": triage.audit}))
