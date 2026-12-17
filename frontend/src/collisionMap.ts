import type { Map, GeoJSONSource } from "maplibre-gl";

import type {
  Feature,
  FeatureCollection,
  Geometry,
} from "geojson";

import {
  COLLISION_COLORS,
} from "./collisionEngine";

import type {
  CollisionAlert,
} from "./collisionEngine";

const SOURCE_ID = "collision-projections";

const LAYER_IDS = [
  "collision-zone-fill",
  "collision-zone-outline",
  "collision-predicted-paths",
  "collision-cpa-line",
  "collision-predicted-points",
  "collision-center",
  "collision-labels",
];

type Position = [number, number];

function createCircle(
  center: Position,
  radiusNm: number,
  steps = 64
): Position[] {
  const coordinates: Position[] = [];

  const latitudeRad = center[1] * Math.PI / 180;

  for (let i = 0; i <= steps; i++) {
    const angle = i / steps * 2 * Math.PI;

    const longitude =
      center[0] +
      radiusNm * Math.cos(angle) /
      (60 * Math.cos(latitudeRad));

    const latitude =
      center[1] +
      radiusNm * Math.sin(angle) / 60;

    coordinates.push([longitude, latitude]);
  }

  return coordinates;
}

export function buildCollisionGeoJSON(
  alerts: CollisionAlert[]
): FeatureCollection {

  const features: Feature<Geometry>[] = [];

  for (const alert of alerts) {

    const color = COLLISION_COLORS[alert.risk_level];

    // Stable vessel colors across replay frames
    const aFirst = alert.vessel_a < alert.vessel_b;

    const colorA = aFirst ? "#38bdf8" : "#facc15";
    const colorB = aFirst ? "#facc15" : "#38bdf8";

    const radiusNm = Math.max(
      0.2,
      alert.cpa_nm / 2 + 0.1
    );

    // Dangerous encounter zone
    features.push({
      type: "Feature",
      geometry: {
        type: "Polygon",
        coordinates: [
          createCircle(
            alert.collision_center,
            radiusNm
          ),
        ],
      },
      properties: {
        kind: "danger-zone",
        pairId: alert.pair_id,
        color,
      },
    });

    // Projected path of vessel A
    features.push({
      type: "Feature",
      geometry: {
        type: "LineString",
        coordinates: alert.path_a ?? [
          alert.position_a,
          alert.predicted_position_a,
        ],
      },
      properties: {
        kind: "predicted-path",
        pairId: alert.pair_id,
        vesselId: alert.vessel_a,
        color: colorA,
      },
    });

    // Projected path of vessel B
    features.push({
      type: "Feature",
      geometry: {
        type: "LineString",
        coordinates: alert.path_b ?? [
          alert.position_b,
          alert.predicted_position_b,
        ],
      },
      properties: {
        kind: "predicted-path",
        pairId: alert.pair_id,
        vesselId: alert.vessel_b,
        color: colorB,
      },
    });

    // Distance between predicted positions
    features.push({
      type: "Feature",
      geometry: {
        type: "LineString",
        coordinates: [
          alert.predicted_position_a,
          alert.predicted_position_b,
        ],
      },
      properties: {
        kind: "cpa-line",
        pairId: alert.pair_id,
        color,
      },
    });

    // Predicted vessel positions
    for (const point of [
      {
        position: alert.predicted_position_a,
        color: colorA,
      },
      {
        position: alert.predicted_position_b,
        color: colorB,
      },
    ]) {
      features.push({
        type: "Feature",
        geometry: {
          type: "Point",
          coordinates: point.position,
        },
        properties: {
          kind: "predicted-point",
          pairId: alert.pair_id,
          color: point.color,
        },
      });
    }

    const tcpaLabel =
      alert.tcpa_minutes !== null
        ? `${alert.tcpa_minutes.toFixed(1)} min`
        : "N/A";

    const label =
      alert.alert_type === "dangerous_proximity"
        ? `DANGEROUS PROXIMITY\nDistance: ${alert.current_distance_nm.toFixed(2)} NM`
        : `${alert.risk_level.toUpperCase()} COLLISION RISK\nCPA: ${alert.cpa_nm.toFixed(2)} NM\nTCPA: ${tcpaLabel}`;

    // Center and CPA/TCPA label
    features.push({
      type: "Feature",
      geometry: {
        type: "Point",
        coordinates: alert.collision_center,
      },
      properties: {
        kind: "collision-center",
        pairId: alert.pair_id,
        color,
        label,
      },
    });
  }

  return {
    type: "FeatureCollection",
    features,
  };
}

export function initializeCollisionLayers(map: Map) {

  if (!map.getSource(SOURCE_ID)) {
    map.addSource(SOURCE_ID, {
      type: "geojson",
      data: {
        type: "FeatureCollection",
        features: [],
      },
    });
  }

  // Transparent danger zone
  if (!map.getLayer("collision-zone-fill")) {
    map.addLayer({
      id: "collision-zone-fill",
      type: "fill",
      source: SOURCE_ID,
      filter: ["==", ["get", "kind"], "danger-zone"],
      paint: {
        "fill-color": ["get", "color"],
        "fill-opacity": 0.15,
      },
    });
  }

  // Dashed danger zone outline
  if (!map.getLayer("collision-zone-outline")) {
    map.addLayer({
      id: "collision-zone-outline",
      type: "line",
      source: SOURCE_ID,
      filter: ["==", ["get", "kind"], "danger-zone"],
      paint: {
        "line-color": ["get", "color"],
        "line-width": 2,
        "line-dasharray": [3, 2],
      },
    });
  }

  // Future trajectories
  if (!map.getLayer("collision-predicted-paths")) {
    map.addLayer({
      id: "collision-predicted-paths",
      type: "line",
      source: SOURCE_ID,
      filter: ["==", ["get", "kind"], "predicted-path"],
      paint: {
        "line-color": ["get", "color"],
        "line-width": 3,
        "line-opacity": 0.95,
        "line-dasharray": [3, 2],
      },
    });
  }

  // CPA segment
  if (!map.getLayer("collision-cpa-line")) {
    map.addLayer({
      id: "collision-cpa-line",
      type: "line",
      source: SOURCE_ID,
      filter: ["==", ["get", "kind"], "cpa-line"],
      paint: {
        "line-color": ["get", "color"],
        "line-width": 3,
      },
    });
  }

  // Future vessel positions
  if (!map.getLayer("collision-predicted-points")) {
    map.addLayer({
      id: "collision-predicted-points",
      type: "circle",
      source: SOURCE_ID,
      filter: ["==", ["get", "kind"], "predicted-point"],
      paint: {
        "circle-radius": 5,
        "circle-color": ["get", "color"],
        "circle-stroke-width": 1.5,
        "circle-stroke-color": "#ffffff",
      },
    });
  }

  // Encounter center
  if (!map.getLayer("collision-center")) {
    map.addLayer({
      id: "collision-center",
      type: "circle",
      source: SOURCE_ID,
      filter: ["==", ["get", "kind"], "collision-center"],
      paint: {
        "circle-radius": 6,
        "circle-color": ["get", "color"],
        "circle-stroke-width": 2,
        "circle-stroke-color": "#ffffff",
      },
    });
  }

  // CPA / TCPA labels
  if (!map.getLayer("collision-labels")) {
    map.addLayer({
      id: "collision-labels",
      type: "symbol",
      source: SOURCE_ID,
      filter: ["==", ["get", "kind"], "collision-center"],
      layout: {
        "text-field": ["get", "label"],
        "text-size": 12,
        "text-offset": [0, 1.5],
        "text-anchor": "top",
        "text-allow-overlap": false,
      },
      paint: {
        "text-color": ["get", "color"],
        "text-halo-color": "#0f172a",
        "text-halo-width": 2,
      },
    });
  }
}

export function updateCollisionLayers(
  map: Map,
  alerts: CollisionAlert[]
) {
  initializeCollisionLayers(map);

  const source = map.getSource(
    SOURCE_ID
  ) as GeoJSONSource | undefined;

  source?.setData(
    buildCollisionGeoJSON(alerts)
  );
}

export function removeCollisionLayers(map: Map) {

  for (const layerId of [...LAYER_IDS].reverse()) {
    if (map.getLayer(layerId)) {
      map.removeLayer(layerId);
    }
  }

  if (map.getSource(SOURCE_ID)) {
    map.removeSource(SOURCE_ID);
  }
}
