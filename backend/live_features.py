"""Causal AIS enrichment for the Piraeus model."""
from functools import lru_cache
import math
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from scipy.spatial import cKDTree

from backend.replay_service import REPLAY_PATH
from backend.data_service import DATA_PATH
from seaguard.simulation.feature_builder import FeatureBuilder

GEO = ["distance_to_port_nm", "bearing_to_port", "distance_to_terminal_nm",
       "harbor_basin_proximity", "distance_to_coast_nm", "distance_to_land_raster"]
WEATHER = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,wind_gusts_10m,visibility,pressure_msl"
POSITIONS = ("PositionReport", "StandardClassBPositionReport", "ExtendedClassBPositionReport")
BOUNDS = [[37.4, 22.95], [38.1, 24.0]]


def parse(packet, now):
    kind = packet["MessageType"]
    meta = packet.get("MetaData") or packet.get("Metadata") or {}
    msg = packet["Message"][kind]
    mmsi = int(meta.get("MMSI") or msg["UserID"])
    if not 1 <= mmsi <= 999999999 or msg.get("Valid") is False:
        raise ValueError("Invalid AIS record")
    part = msg.get("ReportB") or {}
    code = int(msg.get("Type") or msg.get("ShipType") or part.get("ShipType") or 0)
    if kind not in POSITIONS:
        return mmsi, code, None
    lat = float(msg.get("Latitude", meta.get("latitude", meta.get("Latitude"))))
    lon = float(msg.get("Longitude", meta.get("longitude", meta.get("Longitude"))))
    speed, course = float(msg["Sog"]), float(msg["Cog"])
    if not (37.4 <= lat <= 38.1 and 22.95 <= lon <= 24 and
            0 <= speed < 102.3 and 0 <= course < 360):
        raise ValueError("Missing or out-of-range position")
    stamp = meta.get("time_utc") or meta.get("TimeUTC")
    if stamp:
        stamp = str(stamp).replace(" +0000 UTC", "+00:00")
        ts = int(pd.to_datetime(stamp, utc=True).timestamp())
        if not now - 120 <= ts <= now + 5:
            raise ValueError("Stale AIS record")
    else:
        ts = now
    return mmsi, code, dict(timestamp_sec=ts, vessel_id_int=mmsi, lat_raw=lat,
                             lon_raw=lon, course_raw=course, speed_raw=speed)


def weather_values(w):
    values = dict(temperature=w["temperature_2m"] + 273.15,
                  humidity=w["relative_humidity_2m"], wind_speed=w["wind_speed_10m"],
                  wind_direction=w["wind_direction_10m"], gust_factor=w["wind_gusts_10m"],
                  pressure=w["pressure_msl"] * 100, visibility=min(w["visibility"], 24135))
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Non-finite weather")
    return values


@lru_cache(maxsize=1)
def reference():
    cols = GEO + ["lat_raw", "lon_raw", "shiptype", "vessel_superclass_id", "flag_land_ingress"]
    df = pd.concat([pd.read_parquet(p, columns=cols) for p in (REPLAY_PATH, DATA_PATH)])
    codes = {int(k): int(v.iloc[0]) for k, v in df.groupby("shiptype").vessel_superclass_id
             if v.nunique() == 1}
    df = df.dropna(subset=GEO + ["lat_raw", "lon_raw"])
    tree = cKDTree(df[["lat_raw", "lon_raw"]].values * [60, 47.4])
    land = gpd.read_file("data/geography/land/ne_10m_land.shp", bbox=(22.95,37.4,24,38.1))
    shape = shapely.union_all(land.geometry.clip_by_rect(22.9,37.3,24.1,38.2).values)
    shapely.prepare(shape)
    return codes, df, tree, shape


def enrich(df):
    _, ref, tree, land = reference()
    dist, idx = tree.query(df[["lat_raw", "lon_raw"]].values * [60, 47.4])
    if dist.max() > 1:
        return None
    builder = FeatureBuilder()
    df = builder.build_kinematics(df)
    df[GEO] = ref.iloc[idx][GEO].values
    # Coarse Natural Earth polygons can include navigable port basins.
    on_land = shapely.contains_xy(land, df.lon_raw.values, df.lat_raw.values)
    df["flag_land_ingress"] = np.where(dist <= 0.05,
        ref.iloc[idx].flag_land_ingress.values, on_land).astype(int)
    angle = np.radians(df.wind_direction - df.course_raw)
    df["headwind_component"] = df.wind_speed * np.cos(angle)
    df["crosswind_component"] = -df.wind_speed * np.sin(angle)
    return builder.build_quality(builder.build_context(df))
