import type { DetectionData } from './detectionEngine'

export interface MaritimeAlert {
  id: string
  vesselId: string
  tripId: string
  timestamp: number
  type: string
  source: 'physical' | 'ai'
  score: number | null
  features: string[]
}

const ALERT_LABELS: Record<string, string> = {
  speed_anomaly: 'Speed anomaly',
  course_anomaly: 'Course anomaly',
  unexpected_stop: 'Unexpected stop',
  gps_jump: 'GPS jump',
  frozen_position: 'Frozen position',
}

export function getAlerts(
  data: DetectionData,
  replayTimestamp: number
): MaritimeAlert[] {

  const alerts: MaritimeAlert[] = []

  // 1. Physical alerts
  for (const result of data.physical_results) {

    if (
      !result.physical_anomaly ||
      result.timestamp > replayTimestamp
    ) continue

    for (const type of result.anomaly_types) {

      alerts.push({
        id: `physical-${result.vessel_id}-${result.trip_id}-${result.timestamp}-${type}`,
        vesselId: result.vessel_id,
        tripId: result.trip_id,
        timestamp: result.timestamp,
        type: ALERT_LABELS[type] ?? type,
        source: 'physical',
        score: null,
        features: [],
      })
    }
  }

  // 2. Transformer alerts
  for (const window of data.ai_windows) {

    if (
      !window.ai_anomaly ||
      window.available_at > replayTimestamp
    ) continue

    alerts.push({
      id: `ai-${window.vessel_id}-${window.trip_id}-${window.start_timestamp}`,
      vesselId: window.vessel_id,
      tripId: window.trip_id,
      timestamp: window.available_at,
      type: `AI anomaly: ${window.dominant_feature}`,
      source: 'ai',
      score: window.ai_score,
      features: window.anomalous_features,
    })
  }

  // 3. Sort chronologically
  alerts.sort((a, b) => a.timestamp - b.timestamp)

  // 4. Group repeated alerts
  const grouped: MaritimeAlert[] = []
  const lastSeen = new Map<string, number>()

  for (const alert of alerts) {

    const key = JSON.stringify([
      alert.vesselId,
      alert.tripId,
      alert.source,
      alert.type,
    ])

    const previousTimestamp = lastSeen.get(key)

    const groupingInterval =
      alert.source === 'physical' ? 300 : 900

    lastSeen.set(key, alert.timestamp)

    if (
      previousTimestamp !== undefined &&
      alert.timestamp - previousTimestamp <= groupingInterval
    ) continue

    grouped.push(alert)
  }

  // 5. Most recent alerts first
  return grouped.sort(
    (a, b) => b.timestamp - a.timestamp
  )
}