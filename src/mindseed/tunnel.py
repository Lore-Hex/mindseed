# SPDX-License-Identifier: Apache-2.0
"""Transfer only opaque TLS records between a WebSocket and a stream."""
import asyncio
from contextlib import suppress

from aiohttp import WSMsgType

# aiohttp rejects len(message) >= max_msg_size. Leave room on both legs.
FRAME = 32 * 1024
MESSAGE_LIMIT = 64 * 1024


async def relay(ws, reader, writer):
    async def upstream():
        async for msg in ws:
            if msg.type != WSMsgType.BINARY:
                raise ValueError("expected binary frames")
            writer.write(msg.data)
            await writer.drain()

    async def downstream():
        while block := await reader.read(FRAME):
            await ws.send_bytes(block)

    tasks = [asyncio.create_task(fn()) for fn in (upstream, downstream)]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.close()
        with suppress(OSError):
            await writer.wait_closed()
