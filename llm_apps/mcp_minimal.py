"""A minimal Model Context Protocol (MCP) server and client over stdio, standard library only.

MCP messages are JSON-RPC 2.0, one JSON object per line on stdin/stdout for the stdio transport.
This follows specification version 2026-07-28, which is stateless: there is no handshake, and every request
carries its protocol version and client capabilities in _meta. Methods: server/discover, tools/list, tools/call.
It is a teaching subset: real servers should use an official SDK, which also handles resources, prompts,
cancellation, progress, pagination and older protocol versions.

Run the demo (the client starts the server as a subprocess):
    python3 mcp_minimal.py
Run only the server (for a real MCP host to launch):
    python3 mcp_minimal.py --server
"""
import json
import subprocess
import sys

PROTOCOL_VERSION = "2026-07-28"
META = "io.modelcontextprotocol/"  # prefix of the _meta keys the protocol reserves
SERVER_INFO = {"name": "notes-server", "version": "0.2.0"}
CACHE = {"ttlMs": 3_600_000, "cacheScope": "public"}  # required on discover and list results

NOTES = {"refunds": "Refunds are accepted within 7 days of purchase.", "shipping": "Orders ship within 2 working days."}

TOOLS = [
    {
        "name": "search_notes",
        "description": "Search the team's policy notes by keyword and return matching notes.",
        "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    {
        "name": "add",
        "description": "Add two numbers.",
        "inputSchema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]},
    },
]


def call_tool(name, args):
    """Run a tool. Validation errors are returned as tool results with isError, not as protocol errors."""
    if name == "search_notes":
        q = str(args.get("query", "")).lower()
        hits = [f"{k}: {v}" for k, v in sorted(NOTES.items()) if q in k or q in v.lower()]
        return {"content": [{"type": "text", "text": "\n".join(hits) or "No matching notes."}], "isError": False}
    if name == "add":
        a, b = args.get("a"), args.get("b")
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return {"content": [{"type": "text", "text": "Both a and b must be numbers."}], "isError": True}
        return {"content": [{"type": "text", "text": str(a + b)}], "isError": False}
    raise KeyError(name)


def error(mid, code, message, data=None):
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": mid, "error": err}


def handle(msg):
    """Return a response dict for a request, or None for a notification. Nothing is remembered between calls."""
    method, mid, params = msg.get("method"), msg.get("id"), msg.get("params", {})
    if mid is None:  # notifications (e.g. notifications/cancelled) get no reply
        return None
    if method == "initialize":  # an older client: name our versions, because it may show this text to the user
        return error(mid, -32601, f"initialize is not supported; this server speaks MCP {PROTOCOL_VERSION}")
    meta = params.get("_meta", {})
    for key in ("protocolVersion", "clientCapabilities"):
        if META + key not in meta:
            return error(mid, -32602, f"Missing _meta field: {META}{key}")
    version = meta[META + "protocolVersion"]
    if version != PROTOCOL_VERSION:
        return error(mid, -32022, "Unsupported protocol version", {"supported": [PROTOCOL_VERSION], "requested": version})

    if method == "server/discover":
        result = {"supportedVersions": [PROTOCOL_VERSION], "capabilities": {"tools": {}}, **CACHE}
    elif method == "tools/list":
        result = {"tools": TOOLS, **CACHE}
    elif method == "tools/call":
        try:
            result = call_tool(params.get("name"), params.get("arguments", {}))
        except KeyError:
            return error(mid, -32602, f"Unknown tool: {params.get('name')}")
    else:
        return error(mid, -32601, f"Method not found: {method}")
    return {"jsonrpc": "2.0", "id": mid, "result": {"resultType": "complete", **result, "_meta": {META + "serverInfo": SERVER_INFO}}}


def serve():
    # stdout carries protocol messages only; anything else (logs) must go to stderr.
    for line in sys.stdin:
        if not line.strip():
            continue
        reply = handle(json.loads(line))
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


class Client:
    def __init__(self, cmd, name="demo-host"):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.next_id = 1
        self.info = {"name": name, "version": "0.2.0"}

    def request(self, method, params=None, version=PROTOCOL_VERSION):
        mid, self.next_id = self.next_id, self.next_id + 1
        # Sent with every request, so the server needs no memory of earlier ones.
        meta = {META + "protocolVersion": version, META + "clientCapabilities": {}, META + "clientInfo": self.info}
        msg = {"jsonrpc": "2.0", "id": mid, "method": method, "params": {**(params or {}), "_meta": meta}}
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()
        reply = json.loads(self.p.stdout.readline())
        assert reply["id"] == mid
        return reply

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=5)


def demo():
    c = Client([sys.executable, __file__, "--server"])
    found = c.request("server/discover")["result"]
    print("server:", found["_meta"][META + "serverInfo"]["name"], "supports", found["supportedVersions"])
    tools = c.request("tools/list")["result"]["tools"]
    print("tools:", [t["name"] for t in tools])
    r = c.request("tools/call", {"name": "search_notes", "arguments": {"query": "refund"}})
    print("search_notes ->", r["result"]["content"][0]["text"])
    r = c.request("tools/call", {"name": "add", "arguments": {"a": 2, "b": "three"}})
    print("add (bad args) -> isError", r["result"]["isError"], "|", r["result"]["content"][0]["text"])
    r = c.request("tools/call", {"name": "delete_everything", "arguments": {}})
    print("unknown tool -> error", r["error"]["code"], r["error"]["message"])
    r = c.request("tools/list", version="2025-06-18")
    print("old version -> error", r["error"]["code"], r["error"]["message"], "| supported", r["error"]["data"]["supported"])
    c.close()


if __name__ == "__main__":
    serve() if "--server" in sys.argv else demo()
