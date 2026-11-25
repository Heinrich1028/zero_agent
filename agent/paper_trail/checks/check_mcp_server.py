"""Offline checks for the PaperTrail MCP server (no model calls, no network)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from mcp.shared.memory import create_connected_server_and_client_session
from paper_trail.codebuddy.mcp_server import (
    CLI_TOOL_PREFIX,
    ROOT,
    TOOL_NAMES,
    ToolCallLog,
    build_server,
    cache_ttls,
    mcp_config,
    tool_schemas,
    tool_text,
)
from paper_trail.tools import PaperTools

SEARCH_PAYLOAD = [
    {
        "paper": {
            "id": "2602.08025",
            "title": "Memory Agents",
            "summary": "An abstract about long-term memory.",
            "publishedAt": "2026-02-08",
            "authors": [{"name": "Author A"}],
        }
    }
]


class McpServerChecks(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []

        def fake_hf(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            if request.url.path == "/api/papers/search":
                return httpx.Response(200, json=SEARCH_PAYLOAD)
            return httpx.Response(404)

        self.client = httpx.AsyncClient(transport=httpx.MockTransport(fake_hf))
        self.tools = PaperTools(self.client)
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = Path(self.tmp.name) / "mcp_tools.jsonl"
        self.server = build_server(self.tools, ToolCallLog(self.log_path))

    async def asyncTearDown(self):
        await self.client.aclose()
        self.tmp.cleanup()

    def log_records(self):
        if not self.log_path.is_file():
            return []
        return [json.loads(line) for line in self.log_path.read_text().splitlines()]

    async def test_lists_original_agentscope_schemas_in_order(self):
        async with create_connected_server_and_client_session(self.server) as client:
            listed = await client.list_tools()
        self.assertEqual([tool.name for tool in listed.tools], list(TOOL_NAMES))
        for tool, schema in zip(listed.tools, tool_schemas(self.tools)):
            self.assertEqual(tool.description, schema["function"]["description"])
            self.assertEqual(tool.inputSchema, schema["function"]["parameters"])
            self.assertTrue(tool.annotations.readOnlyHint)
        self.assertEqual(self.requests, [])

    async def test_call_returns_same_text_as_direct_tool_and_logs_it(self):
        async with create_connected_server_and_client_session(self.server) as client:
            result = await client.call_tool(
                "search_papers", {"query": "agent memory", "limit": 2}
            )
        self.assertFalse(result.isError)
        self.assertEqual(len(result.content), 1)
        text = result.content[0].text
        data = json.loads(text)
        self.assertTrue(data["ok"])
        self.assertTrue(data["compacted"])
        self.assertEqual(data["data"][0]["id"], "2602.08025")
        self.assertEqual(self.requests[0].url.params["q"], "agent memory")
        self.assertEqual(self.requests[0].url.params["limit"], "2")

        direct = tool_text(await self.tools.search_papers("agent memory", 2))
        self.assertEqual(text, direct)

        records = self.log_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["seq"], 1)
        self.assertEqual(records[0]["tool"], "search_papers")
        self.assertEqual(records[0]["arguments"], {"query": "agent memory", "limit": 2})
        self.assertIs(records[0]["ok"], True)
        self.assertIsNone(records[0]["error"])
        self.assertEqual(records[0]["output"], text)

    async def test_errors_stay_in_band_like_the_original_agent(self):
        async with create_connected_server_and_client_session(self.server) as client:
            invalid = await client.call_tool("read_paper", {"paper": "not-an-id"})
            typo = await client.call_tool("search_papers", {"q": "memory"})
            unknown = await client.call_tool("delete_everything", {})

        # Tool-level validation: the same {"ok": false} payload tools.py returns.
        self.assertFalse(invalid.isError)
        payload = json.loads(invalid.content[0].text)
        self.assertIs(payload["ok"], False)
        self.assertIn("arXiv", payload["error"])

        # Python exceptions become "Error: ..." text, as AgentScope's Toolkit does.
        self.assertFalse(typo.isError)
        self.assertTrue(typo.content[0].text.startswith("Error: "))

        self.assertTrue(unknown.isError)
        self.assertEqual(self.requests, [])

        records = self.log_records()
        self.assertEqual([r["tool"] for r in records], ["read_paper", "search_papers"])
        self.assertIs(records[0]["ok"], False)
        self.assertIn("TypeError", records[1]["error"])

    def test_log_redacts_secrets(self):
        with patch.dict(os.environ, {"HF_TOKEN": "hf_secret_value_123"}):
            ToolCallLog(self.log_path).write({"output": "token=hf_secret_value_123"})
        text = self.log_path.read_text()
        self.assertNotIn("hf_secret_value_123", text)
        self.assertIn("[REDACTED]", text)

    def test_mcp_config_is_absolute_and_uses_this_python(self):
        config = mcp_config("data/paper_trail/x/mcp_tools.jsonl")
        server = config["mcpServers"]["papers"]
        self.assertEqual(server["type"], "stdio")
        self.assertEqual(server["command"], sys.executable)
        self.assertEqual(server["args"][:2], ["-m", "paper_trail.codebuddy.mcp_server"])
        self.assertEqual(
            server["args"][2:], ["--log", str(ROOT / "data/paper_trail/x/mcp_tools.jsonl")]
        )
        self.assertIs(server["defer_loading"], False)
        self.assertEqual(CLI_TOOL_PREFIX, "mcp__papers__")

    def test_cache_ttls_read_without_api_key(self):
        config = Path(self.tmp.name) / "agent.toml"
        config.write_text('model = "x"\ncache_feed_ttl = 60\ncache_paper_ttl = 120\n')
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(cache_ttls(config), (60, 120))


if __name__ == "__main__":
    unittest.main()
