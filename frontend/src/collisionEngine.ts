export type CollisionRiskLevel =
  | "critical"
  | "high"
  | "warning";

export interface CollisionAlert {
  review?: {
    closing:number; entry:number|null; margin:number|null; required:(number|null)[];
    stage:number; labels:string[]; flags:string[]; time:number;
  };
  method?: string;
  learned?: {method:string; distance:number; minutes:number};
  physical?: {distance:number; minutes:number|null; level:string} | null;
  path_a?: [number,number][];
  path_b?: [number,number][];
  pair_id: string;
  vessel_a: string;
  vessel_b: string;
  timestamp: number;

  current_distance_nm: number;
  cpa_nm: number;
  tcpa_minutes: number | null;

  risk_level: CollisionRiskLevel;
  alert_type: "collision_risk" | "dangerous_proximity";

  // Current positions
  position_a: [number, number];
  position_b: [number, number];

  // Predicted positions
  predicted_position_a: [number, number];
  predicted_position_b: [number, number];

  // Predicted encounter center
  collision_center: [number, number];

  // Prediction information
  prediction_timestamp: number;
  projection_minutes: number;

  // Navigation information
  speed_a: number;
  speed_b: number;
  course_a: number;
  course_b: number;
}

export interface CollisionFrame {
  timestamp: number;
  alerts: CollisionAlert[];
}

export interface CollisionData {
  mode: string;
  start_timestamp: number;
  end_timestamp: number;
  interval_seconds: number;
  total_evaluations: number;
  total_alerts: number;
  frames: CollisionFrame[];
}

export const COLLISION_COLORS: Record<
  CollisionRiskLevel,
  string
> = {
  critical: "#dc2626",
  high: "#f97316",
  warning: "#eab308",
};

export function getActiveCollisions(
  data: CollisionData | null,
  timestamp: number
): CollisionAlert[] {
  if (!data || data.frames.length === 0) {
    return [];
  }

  if (
    timestamp < data.start_timestamp ||
    timestamp > data.end_timestamp
  ) {
    return [];
  }

  // Find the latest available frame
  let left = 0;
  let right = data.frames.length - 1;
  let index = -1;

  while (left <= right) {
    const mid = Math.floor((left + right) / 2);

    if (data.frames[mid].timestamp <= timestamp) {
      index = mid;
      left = mid + 1;
    } else {
      right = mid - 1;
    }
  }

  if (index === -1) {
    return [];
  }

  const frame = data.frames[index];

  if (
    timestamp - frame.timestamp >=
    data.interval_seconds
  ) {
    return [];
  }

  return frame.alerts;
}

export function getCollisionStatistics(
  alerts: CollisionAlert[]
) {
  return {
    total: alerts.length,

    critical: alerts.filter(
      (a) => a.risk_level === "critical"
    ).length,

    high: alerts.filter(
      (a) => a.risk_level === "high"
    ).length,

    warning: alerts.filter(
      (a) => a.risk_level === "warning"
    ).length,

    vesselsAtRisk: new Set(
      alerts.flatMap((a) => [
        a.vessel_a,
        a.vessel_b,
      ])
    ).size,
  };
}