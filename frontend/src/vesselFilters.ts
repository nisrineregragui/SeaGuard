import type { ReplayData, VesselState } from './replayEngine'
import type { DetectionData } from './detectionEngine'
import { getPointDetection } from './detectionEngine'

export interface VesselFilters {
  search: string
  vesselType: string
  status: 'all' | 'anomaly' | 'normal' | 'pending'
}

export const DEFAULT_FILTERS: VesselFilters = {
  search: '',
  vesselType: 'all',
  status: 'all',
}

export function filterVessels(
  vessels: VesselState[],
  replayData: ReplayData,
  detectionData: DetectionData | null,
  timestamp: number,
  filters: VesselFilters
): VesselState[] {

  const search = filters.search.trim().toLowerCase()

  return vessels.filter(vessel => {

    // Search by vessel ID
    if (
      search &&
      !vessel.vessel_id.toLowerCase().includes(search)
    ) {
      return false
    }

    // Filter by vessel type
    const trajectory = replayData.trajectories.find(
      t =>
        t.vessel_id === vessel.vessel_id &&
        t.trip_id === vessel.trip_id
    ) as (
      ReplayData['trajectories'][number] & {
        vessel_type?: string
      }
    ) | undefined

    const vesselType =
      trajectory?.vessel_type?.toLowerCase() ?? 'unknown'

    if (
      filters.vesselType !== 'all' &&
      vesselType !== filters.vesselType.toLowerCase()
    ) {
      return false
    }

    // Filter by detection status
    const detection = detectionData
      ? getPointDetection(
          detectionData,
          vessel.vessel_id,
          vessel.trip_id,
          vessel.timestamp,
          timestamp
        )
      : null

    switch (filters.status) {

      case 'anomaly':
        return detection?.isAnomaly === true

      case 'normal':
        return detection?.source === 'none'

      case 'pending':
        return (
          !detection ||
          detection.source === 'partial' ||
          detection.source === 'not_evaluated'
        )

      default:
        return true
    }
  })
}