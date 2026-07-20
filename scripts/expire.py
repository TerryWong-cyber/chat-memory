"""Archive memories whose ``expires_at`` has passed (episodic TTL cleanup).

Run on the SERVER periodically::

    python scripts/expire.py

    # cron example (daily at 03:30 server time):
    #   30 3 * * * cd /opt/chat-memory && /home/release/miniconda3/envs/env_memory/bin/python scripts/expire.py >> expire.log 2>&1

── EXTERNAL INTEGRATION: needs DATABASE_URL wired in .env ──
"""

from __future__ import annotations

import asyncio

from chat_memory.agent import MemoryAgent


async def main() -> None:
    archived = await MemoryAgent().expire_due()
    print(f"archived {archived} expired memories")


if __name__ == "__main__":
    asyncio.run(main())
