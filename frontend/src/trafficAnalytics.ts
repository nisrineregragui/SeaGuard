import type { ReplayData } from './replayEngine'
import type { DetectionData } from './detectionEngine'

import { getVesselStates } from './replayEngine'
import { getPointDetection } from './detectionEngine'
import { getAlerts } from './alertEngine'

export function getTrafficStatistics(
  replayData: ReplayData,
  detectionData: DetectionData | null,
  timestamp: number
) {
  const vessels = getVesselStates(
    replayData.trajectories,
    timestamp
  )

  const fleetComposition: Record<string, number> = {}
  const anomalyDistribution: Record<string, number> = {}

  let flaggedVessels = 0
  let totalSpeed = 0
  let validSpeeds = 0

  for (const vessel of vessels) {
    if (Number.isFinite(vessel.speed)) {
      totalSpeed += vessel.speed
      validSpeeds++
    }

    const trajectory = replayData.trajectories.find(
      t => t.vessel_id === vessel.vessel_id &&
           t.trip_id === vessel.trip_id
    )

    const type = (
      trajectory as { vessel_type?: string } | undefined
    )?.vessel_type ?? 'Unknown'

    fleetComposition[type] =
      (fleetComposition[type] ?? 0) + 1

    if (detectionData) {
      const detection = getPointDetection(
        detectionData,
        vessel.vessel_id,
        vessel.trip_id,
        vessel.timestamp,
        timestamp
      )

      if (detection.isAnomaly) {
        flaggedVessels++
      }
    }
  }

  const alerts = detectionData
    ? getAlerts(detectionData, timestamp)
    : []

  for (const alert of alerts) {
    anomalyDistribution[alert.type] =
      (anomalyDistribution[alert.type] ?? 0) + 1
  }

  return {
    activeVessels: vessels.length,
    totalVessels: replayData.total_vessels,
    flaggedVessels,

    averageSpeed: validSpeeds
      ? totalSpeed / validSpeeds
      : 0,

    totalAlerts: alerts.length,

    anomalyRate: vessels.length
      ? (flaggedVessels / vessels.length) * 100
      : 0,

    fleetComposition,
    anomalyDistribution,
  }
}