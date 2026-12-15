"""Contract test: the API must stay backward compatible with what clients (the chat page, scripts, other
teams) rely on. tests/contracts/api_contract.json is the agreed contract, taken from the OpenAPI schema.

Allowed without breaking anyone: new optional request fields, new response fields, new endpoints.
Breaking (this test fails): removing or retyping a response field, making a response field optional,
removing or retyping a request field, adding a new *required* request field, removing an endpoint.

After an intentional breaking change (e.g. a /v2 API), regenerate the contract and say so in the PR:
    uv run python tests/test_contract.py --update
"""
import json
import sys
from pathlib import Path

CONTRACT = Path(__file__).parent / "contracts" / "api_contract.json"
MODELS = {"AskRequest": "request", "FeedbackRequest": "request",
          "AskResponse": "response", "FeedbackResponse": "response", "FloodResponse": "response"}
ENDPOINTS = [("post", "/ask"), ("post", "/feedback"), ("get", "/flood"), ("get", "/health"),
             ("get", "/livez"), ("get", "/readyz")]


def shape(schema: dict) -> object:
    """The part of a JSON schema a client depends on: types, enums, item types, references."""
    if "$ref" in schema:
        return schema["$ref"].rsplit("/", 1)[-1]
    if "anyOf" in schema:
        return sorted((shape(s) for s in schema["anyOf"]), key=json.dumps)
    out = {k: schema[k] for k in ("type", "enum", "const", "pattern") if k in schema}
    if "items" in schema:
        out["items"] = shape(schema["items"])
    if isinstance(schema.get("additionalProperties"), dict):
        out["values"] = shape(schema["additionalProperties"])
    return out


def current_contract() -> dict:
    from coastal.api import app
    spec = app.openapi()
    models = {}
    for name in MODELS:
        schema = spec["components"]["schemas"][name]
        models[name] = {"required": sorted(schema.get("required", [])),
                        "properties": {p: shape(s) for p, s in schema["properties"].items()}}
    return {"endpoints": [f"{m.upper()} {p}" for m, p in ENDPOINTS if m in spec["paths"].get(p, {})],
            "models": models}


def breaking_changes(agreed: dict, now: dict) -> list[str]:
    problems = [f"endpoint removed: {e}" for e in agreed["endpoints"] if e not in now["endpoints"]]
    for name, kind in MODELS.items():
        old, new = agreed["models"][name], now["models"].get(name)
        if new is None:
            problems.append(f"{name} removed")
            continue
        for prop, old_shape in old["properties"].items():
            if prop not in new["properties"]:
                problems.append(f"{name}.{prop} removed")
            elif new["properties"][prop] != old_shape:
                problems.append(f"{name}.{prop} changed type: {old_shape} -> {new['properties'][prop]}")
        if kind == "response":
            problems += [f"{name}.{p} is no longer always present" for p in old["required"]
                         if p not in new["required"]]
        else:
            problems += [f"{name}.{p} is a new required input" for p in new["required"]
                         if p not in old["required"]]
    return problems


def test_api_is_backward_compatible_with_the_contract():
    agreed = json.loads(CONTRACT.read_text())
    assert breaking_changes(agreed, current_contract()) == []


def test_the_check_catches_breaking_changes():
    agreed = json.loads(CONTRACT.read_text())
    now = json.loads(CONTRACT.read_text())
    del now["models"]["AskResponse"]["properties"]["cost_usd"]
    now["models"]["AskRequest"]["required"].append("user_id")
    now["models"]["AskResponse"]["properties"]["latency_ms"] = {"type": "string"}
    problems = breaking_changes(agreed, now)
    assert any("cost_usd removed" in p for p in problems)
    assert any("user_id is a new required input" in p for p in problems)
    assert any("latency_ms changed type" in p for p in problems)


if __name__ == "__main__" and "--update" in sys.argv:
    sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
    CONTRACT.parent.mkdir(exist_ok=True)
    CONTRACT.write_text(json.dumps(current_contract(), indent=2) + "\n")
    print(f"wrote {CONTRACT}")
