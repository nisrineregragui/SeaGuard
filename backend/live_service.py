"""Streaming state, owned by a single consumer per source."""
from collections import deque, Counter
import logging
import pandas as pd
import torch

from backend import trajectory, review
from backend.live_features import enrich, parse, reference
from seaguard.inference.hybrid_engine import HybridDetectionEngine
from seaguard.safety.collision_detector import CollisionDetector

LABELS = {0:"Unknown", 4:"Tug", 7:"Other", 8:"High speed", 10:"Passenger", 11:"Cargo", 12:"Tanker"}


class Fleet:
    def __init__(self, demo=False):
        self.engine = HybridDetectionEngine()
        self.demo = demo
        self.tracks, self.codes, self.scores, self.checked = {}, {}, {}, {}
        self.collisions = CollisionDetector()
        try:
            self.motion = trajectory.load_model()
        except (OSError, ValueError):
            logging.exception("Trajectory model unavailable. Retaining physical CPA.")
            self.motion = None
        self.profiles = [] if demo else review.load_profiles()
        self.long_models = {}
        for minutes in (5,10,15,30):
            try:
                self.long_models[minutes] = trajectory.load_model(
                    trajectory.MODEL.with_name(f'horizon_{minutes}.npz'))
            except (OSError, ValueError):
                logging.warning("No experimental forecast for %s minutes",minutes)
        self.mapping = {} if demo else reference()[0]

    def accept(self, packet, now, weather):
        try:
            mid, code, row = parse(packet, now)
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        if code and (mid in self.codes or len(self.codes) < 10000):
            self.codes[mid] = (code, now)
        if row is not None:
            self.add({**row, **weather})

    def add(self, row):
        mid, t = row["vessel_id_int"], row["timestamp_sec"]
        if mid not in self.tracks and len(self.tracks) >= 1000:
            return
        q = self.tracks.setdefault(mid, deque(maxlen=2100))
        if q:
            last = q[-1]
            if t <= last["timestamp_sec"]:
                return
            if t - last["timestamp_sec"] > 120 or (self.demo and row["trip_id"] != last["trip_id"]):
                q.clear()
                self.reset(mid)
        row.setdefault("trip_id", str(q[0]["trip_id"] if q else t))
        q.append(row)
        while q[0]["timestamp_sec"] < t - 1980:
            q.popleft()

    def reset(self, mid):
        self.scores.pop(mid, None)
        self.checked.pop(mid, None)

    def window(self, q, cohort):
        end = q[-1]["timestamp_sec"]
        rows = list(q)
        start = max(i for i,r in enumerate(rows) if r["timestamp_sec"] <= end-1800)
        df = pd.DataFrame(rows[max(0,start-2):])
        if not self.demo:
            if "temperature" not in df or df.temperature.isna().any():
                return None, "weather"
            df = enrich(df)
            if df is None:
                return None, "geography"
        df = df.iloc[min(start,2):].copy()
        df["vessel_superclass_id"] = cohort
        # Anchor on a real observation so the existing batch pipeline
        # applies its exact duration, sampling, quality and schema rules.
        windows = self.engine.pipeline.transform(df)
        return (windows[-1], "ready") if windows else (None, "quality")

    def snapshot(self, now):
        self.codes = {k:v for k,v in self.codes.items() if now-v[1] < 21600}
        tracks, physical, vessels, pending = [], [], [], []
        stats = Counter()
        for mid, q in list(self.tracks.items()):
            last = q[-1]
            t = last["timestamp_sec"]
            if now-t > 120:
                del self.tracks[mid]
                self.reset(mid)
                continue
            if t > now:
                continue
            code = self.codes.get(mid, (0,0))[0]
            cohort = last["vessel_superclass_id"] if self.demo else self.mapping.get(code)
            ids = dict(vessel_id=str(mid), trip_id=str(last["trip_id"]))
            recent = [r for r in q if r["timestamp_sec"] >= t-300]
            points = [dict(timestamp=int(r["timestamp_sec"]), latitude=float(r["lat_raw"]),
                           longitude=float(r["lon_raw"]), speed=float(r["speed_raw"]),
                           course=float(r["course_raw"])) for r in recent]
            vessels.append(dict(vessel_id=str(mid), **points[-1]))
            shiptype = last.get("shiptype") if self.demo else code
            label = LABELS.get(cohort, "Unknown")
            if pd.notna(shiptype) and 70 <= shiptype <= 79:
                label = "Cargo"
            raw_type = int(shiptype) if pd.notna(shiptype) else 0
            label = {6:'Passenger',7:'Cargo',8:'Tanker'}.get(raw_type//10,label)
            vessels[-1].update(label=label,shiptype=raw_type)
            tracks.append(dict(**ids, vessel_type=label, points=points))
            signals = self.engine.physical_rules.detect(pd.DataFrame(recent))
            for i,r in enumerate(signals.itertuples()):
                if r.physical_anomaly or i == len(recent)-1:
                    physical.append(dict(**ids, timestamp=int(r.timestamp_sec),
                                         physical_evaluated=i>0, physical_anomaly=bool(r.physical_anomaly),
                                         anomaly_types=r.anomaly_types))
            prev, old, status = self.checked.get(mid, (0,None,"collecting"))
            if old != cohort:
                self.reset(mid)
                prev = 0
            if cohort is None:
                status = "type"
            elif t - q[0]["timestamp_sec"] < 1800:
                status = "collecting"
            elif t-prev >= 30:
                try:
                    window, status = self.window(q, cohort)
                    if window:
                        pending.append((mid, ids, window))
                except Exception:
                    logging.exception("Window processing failed")
                    status = "error"
                self.checked[mid] = (t, cohort, status)
                self.scores.pop(mid, None)
            stats[status] += 1

        for i in range(0, len(pending), 64):
            batch = pending[i:i+64]
            preds = self.engine.transformer.predict(torch.stack([w["features"] for _,_,w in batch]))
            for (mid, ids, w), pred in zip(batch, preds):
                s = self.engine.scorer.score(pred["feature_errors"], w)
                self.scores[mid] = dict(**ids, start_timestamp=w["start_timestamp"],
                    end_timestamp=w["end_timestamp"], available_at=now, live_until=now+30,
                    ai_score=float(s["calibrated_score"]), ai_anomaly=bool(s["is_anomaly"]),
                    dominant_feature=s["dominant_feature"], regime=s["regime"],
                    feature_scores={k:float(v) for k,v in s["feature_scores"].items()},
                    anomalous_features=s["anomalous_features"])
        alerts = self.collisions.detect(vessels, now)
        for a in alerts:
            a["pair_id"] = ":".join(sorted([a["vessel_a"],a["vessel_b"]]))
        forecasts = {}
        if self.motion is not None:
            try:
                forecasts = trajectory.paths(self.motion,self.tracks,now)
                learned = trajectory.encounters(vessels,forecasts,now)
                alerts = trajectory.merge(alerts,learned)
            except Exception:
                logging.exception("Trajectory inference failed. Retaining physical CPA.")
                forecasts = {}
        review.annotate(alerts,vessels,now,self.profiles)
        comparison = {}
        for minutes,model in self.long_models.items():
            try:
                comparison[minutes] = trajectory.paths(model,self.tracks,now,minutes)
            except Exception:
                logging.exception("Comparison unavailable for %s minutes",minutes)
        for track in tracks:
            mid = track["vessel_id"]
            track["longPaths"] = {str(m):values[mid] for m,values in comparison.items() if mid in values}
            if track["vessel_id"] in forecasts:
                track["forecast"] = forecasts[track["vessel_id"]][:7]
        mode = "demo" if self.demo else "live"
        return dict(stats=dict(stats),
            replay=dict(mode=mode, start_timestamp=now-300, end_timestamp=now, duration_seconds=300,
                        total_vessels=len(tracks), total_trajectories=len(tracks), trajectories=tracks,
                        total_observations=sum(len(t["points"]) for t in tracks)),
            detections=dict(total_observations=len(physical), physical_results=physical,
                            total_windows=len(self.scores), ai_windows=list(self.scores.values())),
            collisions=dict(mode=mode, start_timestamp=now, end_timestamp=now, interval_seconds=5,
                            total_evaluations=1, total_alerts=len(alerts),
                            frames=[dict(timestamp=now, alerts=alerts)]))

