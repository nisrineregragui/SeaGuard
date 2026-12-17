"""One upstream connection per process. Only public snapshots reach browsers."""
import asyncio
from contextlib import suppress
import json
import logging
import os
import time
import httpx
import websockets
from websockets.exceptions import WebSocketException
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from backend.live_features import WEATHER, POSITIONS, BOUNDS, weather_values
from backend.live_service import Fleet
from backend.replay_service import load_replay_data, REPLAY_START, REPLAY_END

router = APIRouter()


async def weather_loop(state):
    async with httpx.AsyncClient(timeout=12) as client:
        while True:
            try:
                response = await client.get("https://api.open-meteo.com/v1/forecast",
                    params=dict(latitude=37.88, longitude=23.60, current=WEATHER,
                                wind_speed_unit="ms", timeformat="unixtime"))
                response.raise_for_status()
                w = response.json()["current"]
                state["weather"] = (int(w["time"]), weather_values(w))
                await asyncio.sleep(600)
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                await asyncio.sleep(60)


async def ingest(queue, state, key):
    delay = 2
    while True:
        try:
            async with websockets.connect("wss://stream.aisstream.io/v0/stream",
                                          open_timeout=15, max_size=65536) as ws:
                await ws.send(json.dumps(dict(APIKey=key, BoundingBoxes=[BOUNDS],
                    FilterMessageTypes=[*POSITIONS,"ShipStaticData","StaticDataReport"])))
                state["status"] = "Connected · awaiting AIS"
                while True:
                    packet = json.loads(await asyncio.wait_for(ws.recv(), 90))
                    if not isinstance(packet,dict):
                        continue
                    if "error" in packet or "Error" in packet or packet.get("MessageType") == "Error":
                        state["status"] = "Subscription refused · check AISSTREAM_API_KEY"
                        return
                    if packet.get("MessageType") not in (*POSITIONS,"ShipStaticData","StaticDataReport"):
                        continue
                    state["status"] = "AIS connected"
                    delay = 2
                    now = int(time.time())
                    stamp, weather = state["weather"]
                    await queue.put((packet,now,weather if -60 <= now-stamp <= 1800 else {}))
        except (OSError, TimeoutError, WebSocketException, ValueError):
            state["status"] = "AIS disconnected · retrying"
            await asyncio.sleep(delay)
            delay = min(delay*2,60)


def render(fleet, messages, now):
    for args in messages:
        fleet.accept(*args)
    return fleet.snapshot(now)


def demo_rows():
    return load_replay_data().sort_values("timestamp_sec").to_dict("records")


class Channel:
    def __init__(self, demo):
        self.demo = demo
        self.clients = 0
        self.task = None
        self.frame = None

    async def produce(self):
        workers = []
        try:
            fleet = await asyncio.to_thread(Fleet, self.demo)
            state = {"status":"Connecting to AIS", "weather":(0,{})}
            queue = asyncio.Queue(maxsize=10000)
            if self.demo:
                rows = await asyncio.to_thread(demo_rows)
                now, cursor = REPLAY_START + 3600, 0
                state["status"] = "Recorded AIS · 15×"
            else:
                workers = [asyncio.create_task(ingest(queue,state,os.environ["AISSTREAM_API_KEY"])),
                           asyncio.create_task(weather_loop(state))]
            while True:
                items = []
                if self.demo:
                    while cursor < len(rows) and rows[cursor]["timestamp_sec"] <= now:
                        fleet.add(rows[cursor])
                        cursor += 1
                else:
                    now = int(time.time())
                    for worker in workers:
                        if worker.done():
                            worker.result()
                    while not queue.empty():
                        items.append(queue.get_nowait())
                frame = await asyncio.to_thread(render, fleet, items, now)
                frame["status"] = state["status"]
                if not self.demo:
                    frame["weather"] = now - state["weather"][0] <= 1800
                self.frame = json.dumps(frame, allow_nan=False)
                await asyncio.sleep(2 if self.demo else 5)
                if self.demo:
                    now += 30
                    if now > REPLAY_END:
                        fleet.tracks.clear()
                        fleet.checked.clear()
                        fleet.scores.clear()
                        now, cursor = REPLAY_START+3600, 0
        except Exception:
            logging.exception("Stream stopped")
            self.frame = json.dumps({"status":"Stream stopped · check backend logs"})
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)


channels = {"live":Channel(False), "demo":Channel(True)}


@router.websocket("/api/stream/{source}")
async def stream(ws: WebSocket, source: str):
    if source not in channels or ws.headers.get("origin") not in (
            None, "http://localhost:8000", "http://127.0.0.1:8000", "http://localhost:5173", "http://127.0.0.1:5173"):
        await ws.close(code=1008)
        return
    await ws.accept()
    if source == "live" and not os.getenv("AISSTREAM_API_KEY","").strip():
        await ws.send_json({"status":"Set AISSTREAM_API_KEY on the server or select Stream demo"})
        await ws.close(code=1000)
        return
    channel = channels[source]
    channel.clients += 1
    if channel.task is None:
        channel.task = asyncio.create_task(channel.produce())
    previous = None
    try:
        while True:
            if previous is not channel.frame:
                previous = channel.frame
                await ws.send_text(previous)
            if channel.task.done():
                await ws.close(code=1000)
                return
            try:
                if (await asyncio.wait_for(ws.receive(), .5))["type"] == "websocket.disconnect":
                    break
            except TimeoutError:
                pass
    except WebSocketDisconnect:
        pass
    finally:
        channel.clients -= 1
        if channel.clients == 0:
            task = channel.task
            task.cancel()
            channel.task = channel.frame = None
            with suppress(asyncio.CancelledError):
                await task
