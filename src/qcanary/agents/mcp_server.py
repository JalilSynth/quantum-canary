"""``canary-mcp``: the observatory tools over the Model Context Protocol.

Any MCP client (Claude Desktop, Claude Code, Cursor, an agent of yours) can ask how much BTC is
exposed, run the Q-day Monte Carlo or check the canary. Run with ``qcanary mcp`` (stdio).
Set ``CANARY_COHORTS`` / ``CANARY_FLOWS`` to parquet files to serve chain data instead of the
synthetic default.
"""

from __future__ import annotations

import os
from pathlib import Path

from qcanary.observatory import Observatory

from .tools import make_tools


def load_observatory() -> Observatory:
    cohorts = os.getenv("CANARY_COHORTS")
    if cohorts:
        flows = os.getenv("CANARY_FLOWS")
        return Observatory.from_files(Path(cohorts), Path(flows) if flows else None)
    return Observatory.synthetic()


def build_server(obs: Observatory | None = None):
    from mcp.server.mcpserver import MCPServer

    obs = obs or load_observatory()
    server = MCPServer("quantum-canary")
    for tool in make_tools(obs).values():
        server.add_tool(tool.fn, name=tool.name, description=tool.description)
    return server


def main() -> None:  # pragma: no cover
    build_server().run()


if __name__ == "__main__":  # pragma: no cover
    main()
