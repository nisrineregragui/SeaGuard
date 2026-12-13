import { useEffect, useMemo, useRef, useState } from 'react'
import * as maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'

import type {
  Feature,
  FeatureCollection,
  LineString,
} from 'geojson'

import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url'

import { getVesselStates } from './replayEngine'
import type { ReplayData } from './replayEngine'

import { useReplayClock } from './useReplayClock'

import { getPointDetection } from './detectionEngine'
import type { DetectionData } from './detectionEngine'

import AlertPanel from './AlertPanel'
import VesselPanel from './VesselPanel'
import VesselFilterPanel from './VesselFilterPanel'
import { filterVessels, DEFAULT_FILTERS } from './vesselFilters'
import type { VesselFilters } from './vesselFilters'
import { getAlerts } from './alertEngine'
import type { MaritimeAlert } from './alertEngine'

maplibregl.setWorkerUrl(workerUrl)

const START = 1575950400
const END = 1575964800

type ReplayMode = 'historical' | 'simulation'

function App() {
  const [mode, setMode] = useState<ReplayMode>('simulation')

  return (
    <ReplayDashboard key={mode} mode={mode} onModeChange={setMode} />
  )
}

function ReplayDashboard({ mode, onModeChange }: {
  mode: ReplayMode
  onModeChange: (mode: ReplayMode) => void
}) {
  const endpoint = mode === 'simulation' ? 'simulation' : 'replay' 
  const mapContainer = useRef<HTMLDivElement>(null)
  const map = useRef<maplibregl.Map | null>(null)

  const markers = useRef(
    new Map<string, maplibregl.Marker>()
  )

  const [replayData, setReplayData] =
    useState<ReplayData | null>(null)

  const [detectionData, setDetectionData] =
    useState<DetectionData | null>(null)

  const [mapReady, setMapReady] = useState(false)
  const [error, setError] = useState('')
  const [selectedVesselId, setSelectedVesselId] = useState<string | null>(null)

  const [following, setFollowing] = useState(false)

  const [filters, setFilters] = useState<VesselFilters>({ ...DEFAULT_FILTERS })

  const clock = useReplayClock(
    replayData?.start_timestamp ?? START,
    replayData?.end_timestamp ?? END
  )

  const allStates = useMemo(
    () => replayData ? getVesselStates(replayData.trajectories, clock.timestamp) : [],
    [replayData, clock.timestamp]
  )
  const visibleStates = useMemo(
    () => replayData ? filterVessels(allStates, replayData, detectionData, clock.timestamp, filters) : [],
    [allStates, replayData, detectionData, clock.timestamp, filters]
  )
  const activeVessels = allStates.length
  const anomalousVessels = allStates.filter(v => detectionData && getPointDetection(
    detectionData, v.vessel_id, v.trip_id, v.timestamp, clock.timestamp
  ).isAnomaly).length
  const filtersActive = !!filters.search.trim() || filters.vesselType !== 'all' || filters.status !== 'all'

  const alerts = useMemo(
    () => detectionData ? getAlerts(detectionData, clock.timestamp) : [],
    [detectionData, clock.timestamp]
  )

  function handleSelectAlert(alert: MaritimeAlert) {
    if (!map.current || !mapReady || !replayData) return
    clock.pause()
    setFilters({ ...DEFAULT_FILTERS })
    setFollowing(false)
    setSelectedVesselId(alert.vesselId)

    const marker = markers.current.get(alert.vesselId)
    if (marker) {
      map.current.flyTo({ center: marker.getLngLat(), zoom: Math.max(map.current.getZoom(), 11) })
      return
    }

    // Inactive vessel: focus its last recorded position at alert time.
    const trajectory = replayData.trajectories.find(t =>
      t.vessel_id === alert.vesselId && t.trip_id === alert.tripId
    )
    const pastPoints = trajectory?.points.filter(p => p.timestamp <= alert.timestamp) ?? []
    const point = pastPoints[pastPoints.length - 1]
    if (point) {
      map.current.flyTo({ center: [point.longitude, point.latitude], zoom: 11 })
    }
  }

  // ==========================================
  // 1. INITIALIZE MAP
  // ==========================================

  useEffect(() => {
    if (!mapContainer.current) return

    const instance = new maplibregl.Map({
      container: mapContainer.current,
      style:
        'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',
      center: mode === 'simulation' ? [25, 34] : [23.60, 37.88],
      zoom: mode === 'simulation' ? 7 : 10,
      pitch: 0,
      bearing: 0,
    })

    map.current = instance

    instance.addControl(
      new maplibregl.NavigationControl(),
      'top-right'
    )

    instance.addControl(
      new maplibregl.FullscreenControl(),
      'top-right'
    )

    instance.addControl(
      new maplibregl.ScaleControl(),
      'bottom-left'
    )

    instance.on('load', () => {
      setMapReady(true)
    })

    const currentMarkers = markers.current

    return () => {
      currentMarkers.forEach(marker => marker.remove())
      currentMarkers.clear()

      instance.remove()
      map.current = null
      setMapReady(false)
    }
  }, [mode])

  // ==========================================
  // 2. LOAD HISTORICAL AIS DATA
  // ==========================================

  useEffect(() => {
    const controller = new AbortController()

    async function loadReplay() {
      try {
        const response = await fetch(
          `http://localhost:8000/api/${endpoint}`,
          { signal: controller.signal }
        )

        if (!response.ok) {
          throw new Error(`Replay HTTP ${response.status}`)
        }

        const data: ReplayData = await response.json()

        if (!controller.signal.aborted) {
          setReplayData(data)
        }
      } catch (error) {
        if (!controller.signal.aborted) {
          setError(String(error))
        }
      }
    }

    void loadReplay()

    return () => controller.abort()
  }, [endpoint])

  // ==========================================
  // 3. LOAD HYBRID DETECTION RESULTS
  // ==========================================

  useEffect(() => {
    const controller = new AbortController()

    if (!replayData) return

    async function loadDetections() {
      try {
        const response = await fetch(
          `http://localhost:8000/api/${endpoint}/detections`,
          { signal: controller.signal }
        )

        if (!response.ok) {
          throw new Error(
            `Detection HTTP ${response.status}`
          )
        }

        const data: DetectionData = await response.json()

        if (!controller.signal.aborted) {
          setDetectionData(data)
        }
      } catch (error) {
        if (!controller.signal.aborted) {
          setError(String(error))
        }
      }
    }

    void loadDetections()

    return () => controller.abort()
  }, [endpoint, replayData])

  // ==========================================
  // 4. FIT MAP TO REPLAY AREA
  // ==========================================

  useEffect(() => {
    if (!mapReady || !map.current || !replayData) return

    const bounds = new maplibregl.LngLatBounds()

    replayData.trajectories.forEach(trajectory => {
      trajectory.points.forEach(point => {
        bounds.extend([
          point.longitude,
          point.latitude,
        ])
      })
    })

    if (!bounds.isEmpty()) {
      map.current.fitBounds(bounds, {
        padding: 100,
        maxZoom: 12,
        duration: 1500,
      })
    }
  }, [mapReady, replayData])

  // ==========================================
  // 5. DYNAMIC COLORED TRAJECTORIES
  // ==========================================

  useEffect(() => {
    if (!mapReady || !map.current || !replayData) return

    const instance = map.current

    const features: Feature<LineString>[] = []

    const visibleIds = new Set(visibleStates.map(v => v.vessel_id))
    for (const trajectory of replayData.trajectories) {
      if (filtersActive && !visibleIds.has(trajectory.vessel_id)) continue
      const points = trajectory.points

      for (let i = 1; i < points.length; i++) {
        const previous = points[i - 1]
        const current = points[i]

        // Never display future observations
        if (current.timestamp > clock.timestamp) {
          break
        }

        const gap =
          current.timestamp - previous.timestamp

        // Avoid connecting distant observations
        if (gap <= 0 || gap > 900) continue

        const detection = detectionData
          ? getPointDetection(
              detectionData,
              trajectory.vessel_id,
              trajectory.trip_id,
              current.timestamp,
              clock.timestamp
            )
          : null

        features.push({
          type: 'Feature',

          geometry: {
            type: 'LineString',
            coordinates: [
              [
                previous.longitude,
                previous.latitude,
              ],
              [
                current.longitude,
                current.latitude,
              ],
            ],
          },

          properties: {
            vessel_id: trajectory.vessel_id,
            trip_id: trajectory.trip_id,

            color:
              detection?.color ?? '#9ca3af',

            is_anomaly:
              detection?.isAnomaly ?? false,

            detection_source:
              detection?.source ?? 'not_evaluated',
          },
        })
      }
    }

    const geojson: FeatureCollection<LineString> = {
      type: 'FeatureCollection',
      features,
    }

    const source = instance.getSource(
      'replay-trajectories'
    ) as maplibregl.GeoJSONSource | undefined

    if (source) {
      source.setData(geojson)
    } else {
      instance.addSource('replay-trajectories', {
        type: 'geojson',
        data: geojson,
      })

      instance.addLayer({
        id: 'replay-trajectory-lines',
        type: 'line',
        source: 'replay-trajectories',

        layout: {
          'line-join': 'round',
          'line-cap': 'round',
        },

        paint: {
          'line-color': ['get', 'color'],
          'line-width': 3,
          'line-opacity': 0.9,
        },
      })
    }
  }, [
    mapReady,
    replayData,
    detectionData,
    clock.timestamp,
    visibleStates,
    filtersActive,
  ])

  // ==========================================
  // 6. UPDATE VESSELS AND POPUPS
  // ==========================================

  useEffect(() => {
    if (!mapReady || !map.current || !replayData) return

    const states = visibleStates

    const activeIds = new Set(
      states.map(vessel => vessel.vessel_id)
    )


    // Remove inactive vessels
    markers.current.forEach((marker, id) => {
      if (!activeIds.has(id)) {
        marker.remove()
        markers.current.delete(id)
      }
    })

    for (const vessel of states) {
      let marker = markers.current.get(
        vessel.vessel_id
      )

      // Retrieve available detection results
      const detection = detectionData
        ? getPointDetection(
            detectionData,
            vessel.vessel_id,
            vessel.trip_id,
            vessel.timestamp,
            clock.timestamp
          )
        : null


      // Create vessel marker
      if (!marker) {
        const element = document.createElement('div')

        element.style.width = '20px'
        element.style.height = '28px'
        element.style.cursor = 'pointer'

        element.innerHTML = `
          <svg
            width="20"
            height="28"
            viewBox="0 0 20 28"
          >
            <path
              d="M10 1 L19 26 L10 21 L1 26 Z"
              fill="#38bdf8"
              stroke="#ffffff"
              stroke-width="1"
            />
          </svg>
        `

        marker = new maplibregl.Marker({
          element,
          rotationAlignment: 'map',
        })
          .setLngLat([
            vessel.longitude,
            vessel.latitude,
          ])
          .addTo(map.current)

        element.addEventListener('click', event => {
          event.stopPropagation()
          setFollowing(false)
          setSelectedVesselId(vessel.vessel_id)
        })

        markers.current.set(
          vessel.vessel_id,
          marker
        )
      }

      // Update position and orientation
      marker.setLngLat([
        vessel.longitude,
        vessel.latitude,
      ])

      marker.setRotation(vessel.course)

      // Determine vessel status
      const status = detection?.isAnomaly
        ? 'ANOMALY DETECTED'
        : detection?.source === 'none'
          ? 'NO ANOMALY DETECTED'
          : 'PARTIALLY / NOT EVALUATED'

      // Update marker color
      const vesselPath = marker
        .getElement()
        .querySelector('path')

      vesselPath?.setAttribute(
        'fill',
        detection?.isAnomaly
          ? '#dc2626'
          : '#38bdf8'
      )

      // Update hover information
      marker.getElement().title =
        `Vessel: ${vessel.vessel_id}\n` +
        `Speed: ${vessel.speed.toFixed(1)} kn\n` +
        `Course: ${vessel.course.toFixed(1)}°\n` +
        `Status: ${status}`


    }


  }, [
    clock.timestamp,
    replayData,
    detectionData,
    mapReady,
    visibleStates,
  ])

  // Follow the selected vessel while it is visible.
  useEffect(() => {
    if (!following || !selectedVesselId || !mapReady || !map.current) return
    const vessel = visibleStates.find(v => v.vessel_id === selectedVesselId)
    if (!vessel) return
    map.current.jumpTo({ center: [vessel.longitude, vessel.latitude] })
  }, [following, selectedVesselId, mapReady, visibleStates])

  // ==========================================
  // 7. USER INTERFACE
  // ==========================================

  return (
    <>
      {/* Full-screen map */}

      <div
        ref={mapContainer}
        style={{
          position: 'fixed',
          inset: 0,
          width: '100vw',
          height: '100vh',
        }}
      />

      {/* SeaGuard header */}

      <div
        style={{
          position: 'fixed',
          top: 20,
          left: 20,
          width: '280px',
          maxWidth: 'calc(100vw - 40px)',
          boxSizing: 'border-box',
          maxHeight: '65vh',
          scrollbarWidth: 'thin',
          scrollbarColor: '#475569 #0f172a',
          overflowY: 'auto',
          background: '#0f172a',
          border: '1px solid #334155',
          borderRadius: 12,
          padding: '14px 16px',
          color: '#ffffff',
          zIndex: 10,
          textAlign: 'left',
        }}
      >
        <h2 style={{
          margin: 0,
          color: '#38bdf8',
        }}>
          SeaGuard
        </h2>

        <small style={{ color: '#94a3b8' }}>
          Maritime Surveillance Platform
        </small>

        <hr style={{
          border: '1px solid #334155',
          margin: '15px 0',
        }} />

        <label style={{ display: 'block', fontSize: 12, color: '#94a3b8' }}>
          DATA SOURCE
          <select
            value={mode}
            onChange={event => onModeChange(event.target.value as ReplayMode)}
            style={{ display: 'block', width: '100%', marginTop: 6,
              padding: 8, background: '#1e293b', color: '#ffffff',
              border: '1px solid #475569', borderRadius: 6 }}
          >
            <option value="historical">Historical Replay</option>
            <option value="simulation">AIS Simulation</option>
          </select>
        </label>

        <p>
          Active vessels:{' '}
          <strong style={{ color: '#38bdf8' }}>
            {activeVessels}
          </strong>
          {' / '}
          {replayData?.total_vessels ?? 0}
        </p>

        <p>
          Flagged active vessels:{' '}
          <strong style={{ color: '#ef4444' }}>
            {anomalousVessels}
          </strong>
        </p>

        <p style={{ fontSize: 12 }}>
          Detection data:{' '}
          <span style={{
            color: detectionData
              ? '#22c55e'
              : '#eab308',
          }}>
            {detectionData ? 'READY' : 'LOADING'}
          </span>
        </p>

        {error && (
          <p style={{ color: '#ef4444' }}>
            {error}
          </p>
        )}
      <VesselFilterPanel
        filters={filters}
        onChange={setFilters}
        visibleCount={visibleStates.length}
        totalCount={activeVessels}
      />
      {/* Map legend */}

      <div
        style={{
          marginTop: 16,
          background: '#0f172a',
          border: '1px solid #334155',
          borderRadius: 12,
          padding: '15px 20px',
          color: '#ffffff',
          zIndex: 10,
          textAlign: 'left',
          fontSize: 13,
        }}
      >
        <strong style={{ color: '#38bdf8' }}>
          MAP LEGEND
        </strong>

        {[
          {
            color: '#16a34a',
            label: 'No anomaly detected',
          },
          {
            color: '#dc2626',
            label: 'Anomaly detected',
          },
          {
            color: '#9ca3af',
            label: 'Incomplete evaluation',
          },
          {
            color: '#38bdf8',
            label: 'Active vessel',
          },
        ].map(item => (
          <div
            key={item.label}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              marginTop: 10,
            }}
          >
            <span
              style={{
                display: 'inline-block',
                width: 25,
                height: 4,
                borderRadius: 3,
                background: item.color,
              }}
            />

            {item.label}
          </div>
        ))}
      </div>

      </div>

      {selectedVesselId && replayData ? (
        <VesselPanel
          key={selectedVesselId}
          vesselId={selectedVesselId}
          replayData={replayData}
          detectionData={detectionData}
          timestamp={clock.timestamp}
          following={following}
          onToggleFollow={() => {
            if (!following) setFilters({ ...DEFAULT_FILTERS })
            setFollowing(value => !value)
          }}
          onClose={() => {
            setFollowing(false)
            setSelectedVesselId(null)
          }}
        />
      ) : (
        <AlertPanel alerts={alerts} onSelectAlert={handleSelectAlert} />
      )}

      {/* Replay controller */}

      <div
        style={{
          position: 'fixed',
          bottom: 35,
          left: '50%',
          transform: 'translateX(-50%)',
          width: 'min(750px, 85vw)',
          background: '#0f172a',
          border: '1px solid #334155',
          borderRadius: 16,
          padding: 20,
          color: '#ffffff',
          zIndex: 10,
          boxShadow: '0 8px 30px #00000066',
        }}
      >
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
          }}
        >
          <strong style={{ color: '#38bdf8' }}>
            {mode === 'simulation' ? 'AIS SIMULATION' : 'HISTORICAL REPLAY'}
          </strong>

          <span>
            {new Date(clock.timestamp * 1000)
              .toISOString()
              .slice(0, 19)
              .replace('T', ' ')} UTC
          </span>
        </div>

        <input
          type="range"
          min={replayData?.start_timestamp ?? START}
          max={replayData?.end_timestamp ?? END}
          step={1}
          value={Math.floor(clock.timestamp)}
          onChange={event =>
            clock.seek(Number(event.target.value))
          }
          disabled={!replayData || !mapReady || !detectionData}
          style={{
            width: '100%',
            marginTop: 20,
            accentColor: '#38bdf8',
          }}
        />

        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            fontSize: 12,
            color: '#94a3b8',
          }}
        >
          <span>{new Date((replayData?.start_timestamp ?? START) * 1000).toISOString().slice(11, 19)}</span>
          <span>{new Date((replayData?.end_timestamp ?? END) * 1000).toISOString().slice(11, 19)}</span>
        </div>

        <div
          style={{
            display: 'flex',
            justifyContent: 'center',
            alignItems: 'center',
            gap: 12,
            marginTop: 20,
            flexWrap: 'wrap',
          }}
        >
          <button onClick={clock.reset}>
            Reset
          </button>

          <button
            disabled={!replayData || !mapReady || !detectionData}
            onClick={
              clock.playing
                ? clock.pause
                : clock.play
            }
            style={{
              background: '#0284c7',
              color: '#ffffff',
              padding: '10px 24px',
            }}
          >
            {clock.playing
              ? 'Pause'
              : 'Play'}
          </button>

          {[1, 10, 60, 120].map(speed => (
            <button
              key={speed}
              onClick={() => clock.setSpeed(speed)}
              style={{
                background:
                  clock.speed === speed
                    ? '#0284c7'
                    : '#1e293b',
                color: '#ffffff',
              }}
            >
              {speed}×
            </button>
          ))}
        </div>
      </div>
    </>
  )
}

export default App
