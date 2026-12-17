export interface PhysicalResult {
  vessel_id: string
  trip_id: string
  timestamp: number
  physical_anomaly: boolean
  physical_evaluated: boolean
  anomaly_types: string[]
}

export interface AIWindow {
  vessel_id: string
  trip_id: string
  start_timestamp: number
  end_timestamp: number
  available_at: number
  live_until?: number
  ai_score: number
  ai_anomaly: boolean
  dominant_feature: string
  regime: string
  feature_scores: Record<string, number>
  anomalous_features: string[]
}

export interface DetectionData {
  total_observations: number
  total_windows: number
  physical_results: PhysicalResult[]
  ai_windows: AIWindow[]
}

export function getPointDetection(
  data: DetectionData,
  vesselId: string,
  tripId: string,
  pointTimestamp: number,
  replayTimestamp: number
) {
  const physical = data.physical_results.find(
    result =>
      result.vessel_id === vesselId &&
      result.trip_id === tripId &&
      result.timestamp === pointTimestamp &&
      result.timestamp <= replayTimestamp
  )

  const windows = data.ai_windows.filter(
    window =>
      window.vessel_id === vesselId &&
      window.trip_id === tripId &&
      window.start_timestamp <= pointTimestamp &&
      (window.live_until ?? window.end_timestamp) >= pointTimestamp &&
      window.available_at <= replayTimestamp
  )

  const bestWindow = windows.reduce<AIWindow | undefined>(
    (best, current) =>
      !best || current.ai_score > best.ai_score
        ? current
        : best,
    undefined
  )

  const aiAnomaly = windows.some(
    window => window.ai_anomaly
  )

  const physicalAnomaly =
    physical?.physical_anomaly ?? false

  const aiEvaluated = windows.length > 0

  const physicalEvaluated =
    physical?.physical_evaluated ?? false

  const isAnomaly = aiAnomaly || physicalAnomaly

  let source = 'not_evaluated'

  if (aiAnomaly && physicalAnomaly) {
    source = 'hybrid'
  } else if (physicalAnomaly) {
    source = 'physical'
  } else if (aiAnomaly) {
    source = 'ai'
  } else if (aiEvaluated && physicalEvaluated) {
    source = 'none'
  } else if (aiEvaluated || physicalEvaluated) {
    source = 'partial'
  }

  const color = isAnomaly
    ? '#dc2626'
    : source === 'none'
      ? '#16a34a'
      : '#9ca3af'

  return {
    isAnomaly,
    aiAnomaly,
    physicalAnomaly,
    aiEvaluated,
    physicalEvaluated,
    source,
    color,
    aiScore: bestWindow?.ai_score ?? null,
    dominantFeature: bestWindow?.dominant_feature ?? null,
    regime: bestWindow?.regime ?? null,
    anomalyTypes: physical?.anomaly_types ?? [],
    anomalousFeatures: bestWindow?.anomalous_features ?? [],
  }
}