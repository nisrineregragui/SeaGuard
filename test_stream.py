import asyncio
import os
import json
import unittest
from unittest.mock import patch
import pandas as pd
import torch
from fastapi.testclient import TestClient
from backend.main import app
from backend.live_service import Fleet
from backend.live_features import weather_values
from backend.stream import demo_rows, REPLAY_START

START = 1700000000
MID = 123456789
W = weather_values(dict(temperature_2m=20, relative_humidity_2m=70, wind_speed_10m=4,
                        wind_direction_10m=90, wind_gusts_10m=6, pressure_msl=1010, visibility=20000))


def packet(kind="PositionReport", **fields):
    return {"MetaData":{"MMSI":MID}, "MessageType":kind, "Message":{kind:fields}}


def position(n):
    return packet(Latitude=37.8445-n*.00015, Longitude=23.6178, Sog=2., Cog=180.)


class LiveTest(unittest.TestCase):
    def test_raw(self):
        f = Fleet()
        f.accept(packet("ShipStaticData", Type=70), START, {})
        for n in range(60):
            f.accept(position(n), START+n*30, W)
        self.assertEqual(f.snapshot(START+1770)["stats"], {"collecting":1})
        f.accept(position(60), START+1800, W)
        f.accept(position(60), START+1800, W)
        f.accept(position(50), START+1500, W)
        f.accept(packet(Latitude=91, Longitude=181, Sog=102.3, Cog=360), START+1801,W)
        self.assertEqual(len(f.tracks[MID]), 61)
        result = f.snapshot(START+1800)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["stats"], {"ready":1})
        f.accept(packet("ShipStaticData", Type=98), START+1801, {})
        self.assertEqual(f.snapshot(START+1801)["stats"], {"type":1})
        self.assertFalse(f.scores)
        f.accept(position(61), START+2000, W)
        self.assertEqual(len(f.tracks[MID]),1)
        self.assertFalse(f.snapshot(START+2121)["replay"]["trajectories"])

    def test_batch_equivalence(self):
        f = Fleet(True)
        now = REPLAY_START + 3600
        for row in demo_rows():
            if row["timestamp_sec"] <= now:
                f.add(row)
        frame = f.snapshot(now)
        scores = frame["detections"]["ai_windows"]
        self.assertTrue(scores)
        for s in scores:
            q = f.tracks[int(s["vessel_id"])]
            df = pd.DataFrame(q)
            df = df[df.timestamp_sec >= s["start_timestamp"]]
            # Independent batch run on the same grid, with identical right boundary.
            w = f.engine.pipeline.transform(df)[0]
            live, _ = f.window(q, q[-1]["vessel_superclass_id"])
            self.assertTrue(torch.equal(w["features"],live["features"]))
            _, batch = f.engine.detect(df)
            self.assertAlmostEqual(s["ai_score"], batch.iloc[0].ai_score, places=5)

    def test_missing_inputs(self):
        f = Fleet()
        for n in range(61):
            f.accept(position(n), START+n*30, {})
        self.assertEqual(f.snapshot(START+1800)["stats"], {"type":1})
        f.accept(packet("ShipStaticData",Type=71),START+1800,{})
        self.assertEqual(f.mapping[71],7)
        self.assertEqual(f.snapshot(START+1800)["stats"], {"weather":1})
        self.assertFalse(f.scores)

    def test_mock_provider(self):
        class Feed:
            async def __aenter__(self):
                self.events = iter([packet("ShipStaticData",Type=70),position(1)])
                return self

            async def __aexit__(self, *args):
                pass

            async def send(self, subscription):
                assert json.loads(subscription)["APIKey"] == "local-test"

            async def recv(self):
                event = next(self.events, None)
                if event is None:
                    await asyncio.Future()
                return json.dumps(event)

        async def local_weather(state):
            await asyncio.Future()

        with patch.dict(os.environ,AISSTREAM_API_KEY="local-test"), \
             patch("backend.stream.websockets.connect",return_value=Feed()), \
             patch("backend.stream.weather_loop",local_weather), TestClient(app) as client:
            with client.websocket_connect("/api/stream/live") as ws:
                ws.receive_json()
                frame = ws.receive_json()
                self.assertEqual(frame["replay"]["total_vessels"],1)
                self.assertNotIn("local-test",json.dumps(frame))

    def test_socket(self):
        with TestClient(app) as client:
            with patch.dict(os.environ, AISSTREAM_API_KEY=""):
                with client.websocket_connect("/api/stream/live") as ws:
                    self.assertIn("AISSTREAM_API_KEY", ws.receive_json()["status"])
            with client.websocket_connect("/api/stream/demo") as ws:
                first, second = ws.receive_json(), ws.receive_json()
                self.assertTrue(first["detections"]["ai_windows"])
                self.assertEqual(second["replay"]["end_timestamp"]-first["replay"]["end_timestamp"],30)
            self.assertEqual(client.get("/api/replay").status_code,200)


if __name__ == "__main__":
    unittest.main()
