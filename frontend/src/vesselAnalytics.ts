import type { ReplayData } from './replayEngine'
import type { DetectionData } from './detectionEngine'

export interface NavigationPoint {
  timestamp: number
  time: string
  speed: number
  course: number
  acceleration: number | null
}

export interface ScorePoint {
  timestamp: number
  time: string
  score: number
  threshold: number
  isAnomaly: boolean
  dominantFeature: string
}

function formatTime(timestamp: number): string {
  return new Date(timestamp * 1000)
    .toISOString()
    .slice(11, 19)
}

export function getNavigationHistory(
  data: ReplayData,
  vesselId: string,
  replayTimestamp: number
): NavigationPoint[] {

  const history: NavigationPoint[] = []

  const trajectories = data.trajectories.filter(
    trajectory => trajectory.vessel_id === vesselId
  )

  for (const trajectory of trajectories) {

    const points = trajectory.points
      .filter(point => point.timestamp <= replayTimestamp)
      .sort((a, b) => a.timestamp - b.timestamp)

    for (let i = 0; i < points.length; i++) {

      const current = points[i]
      const previous = points[i - 1]

      let acceleration: number | null = null

      if (previous) {

        const dt =
          current.timestamp - previous.timestamp

        if (dt > 0 && dt <= 900) {
          acceleration =
            (current.speed - previous.speed) / dt
        }
      }

      history.push({
        timestamp: current.timestamp,
        time: formatTime(current.timestamp),
        speed: current.speed,
        course: current.course,
        acceleration,
      })
    }
  }

  return history.sort(
    (a, b) => a.timestamp - b.timestamp
  )
}

export function getScoreHistory(
  data: DetectionData,
  vesselId: string,
  replayTimestamp: number
): ScorePoint[] {

  return data.ai_windows
    .filter(window =>
      window.vessel_id === vesselId &&
      window.available_at <= replayTimestamp
    )
    .map(window => ({
      timestamp: window.available_at,
      time: formatTime(window.available_at),
      score: window.ai_score,
      threshold: 1,
      isAnomaly: window.ai_anomaly,
      dominantFeature: window.dominant_feature,
    }))
    .sort((a, b) => a.timestamp - b.timestamp)
}