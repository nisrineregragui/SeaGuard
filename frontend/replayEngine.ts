export interface ReplayPoint {
  timestamp: number
  latitude: number
  longitude: number
  speed: number
  course: number
}

export interface ReplayTrajectory {
  vessel_id: string
  trip_id: string
  points: ReplayPoint[]
}

export interface ReplayData {
  mode: string
  start_timestamp: number
  end_timestamp: number
  duration_seconds: number
  total_vessels: number
  total_observations: number
  total_trajectories: number
  trajectories: ReplayTrajectory[]
}

export interface VesselState extends ReplayPoint {
  vessel_id: string
  trip_id: string
  interpolated: boolean
}

const MAX_GAP = 900

export function getVesselStates(
  trajectories: ReplayTrajectory[],
  timestamp: number
): VesselState[] {

  const vessels = new Map<string, VesselState>()

  for (const trajectory of trajectories) {
    const points = trajectory.points

    let previous: ReplayPoint | undefined
    let next: ReplayPoint | undefined

    for (const point of points) {
      if (point.timestamp <= timestamp) {
        previous = point
      } else {
        next = point
        break
      }
    }

    // Vessel not yet observed
    if (!previous) continue

    // Hide stale positions
    if (timestamp - previous.timestamp > MAX_GAP) {
      continue
    }

    let state: VesselState = {
      ...previous,
      vessel_id: trajectory.vessel_id,
      trip_id: trajectory.trip_id,
      interpolated: false,
    }

    // Smooth visual interpolation
    if (next) {
      const gap = next.timestamp - previous.timestamp

      if (gap > 0 && gap <= MAX_GAP) {
        const ratio =
          (timestamp - previous.timestamp) / gap

        const courseDelta =
          ((next.course - previous.course + 540) % 360) - 180

        state = {
          ...state,

          latitude:
            previous.latitude +
            (next.latitude - previous.latitude) * ratio,

          longitude:
            previous.longitude +
            (next.longitude - previous.longitude) * ratio,

          speed:
            previous.speed +
            (next.speed - previous.speed) * ratio,

          course:
            (previous.course + courseDelta * ratio + 360) % 360,

          interpolated: ratio > 0,
        }
      }
    }

    const existing = vessels.get(trajectory.vessel_id)

    if (!existing || state.timestamp > existing.timestamp) {
      vessels.set(trajectory.vessel_id, state)
    }
  }

  return Array.from(vessels.values())
}