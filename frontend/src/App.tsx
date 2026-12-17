import Operations from './Operations'
import Forecast from './ForecastPanel'
import { useEffect, useMemo, useRef, useState } from 'react'
import * as maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'

import type {
  Feature,
  FeatureCollection,
  LineString,
  Point,
} from 'geojson'

import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url'

import { getVesselStates } from './replayEngine'
import type { ReplayData } from './replayEngine'

import { useReplayClock } from './useReplayClock'

import { getPointDetection } from './detectionEngine'
import type { DetectionData } from './detectionEngine'

import AlertPanel from './AlertPanel'
import TrafficPanel from './TrafficPanel'
import CollisionPanel from './CollisionPanel'
import { getActiveCollisions } from './collisionEngine'
import type { CollisionData, CollisionAlert } from './collisionEngine'
import { updateCollisionLayers, removeCollisionLayers } from './collisionMap'
import VesselPanel from './VesselPanel'
import VesselFilterPanel from './VesselFilterPanel'
import { filterVessels, DEFAULT_FILTERS } from './vesselFilters'
import type { VesselFilters } from './vesselFilters'
import { getAlerts } from './alertEngine'
import type { MaritimeAlert } from './alertEngine'

maplibregl.setWorkerUrl(workerUrl)

const START = 1575950400
const END = 1575964800

type Basemap = 'dark' | 'light' | 'satellite'

const BASEMAPS: Record<Basemap, string | maplibregl.StyleSpecification> = {
  dark: 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',
  light: 'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json',
  satellite: {
    version: 8,
    glyphs: 'https://basemaps.cartocdn.com/fonts/{fontstack}/{range}.pbf',
    sources: { imagery: { type: 'raster', tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'], tileSize: 256, maxzoom: 19, attribution: 'Imagery © Esri and its contributors' } },
    layers: [{ id: 'imagery', type: 'raster', source: 'imagery' }],
  },
}

type ReplayMode = 'historical' | 'simulation' | 'live' | 'demo'

function App() {
  const [mode, setMode] = useState<ReplayMode>(window.location.hash === '#live' ? 'live' : window.location.hash === '#demo' ? 'demo' : 'simulation')

  return (
    <ReplayDashboard key={mode} mode={mode} onModeChange={setMode} />
  )
}

function ReplayDashboard({ mode, onModeChange }: {
  mode: ReplayMode
  onModeChange: (mode: ReplayMode) => void
}) {
  const streaming = mode === 'live' || mode === 'demo'
  const [streamStatus, setStreamStatus] = useState('Connecting…')
  const [coverage, setCoverage] = useState('')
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

  const [trafficOpen, setTrafficOpen] = useState(false)
  const [collisionOpen, setCollisionOpen] = useState(false)
  const [collisionData, setCollisionData] = useState<CollisionData | null>(null)
  const [collisionError, setCollisionError] = useState('')
  const [following, setFollowing] = useState(false)
  const [basemap, setBasemap] = useState<Basemap>('dark')
  const [styleRevision, setStyleRevision] = useState(0)
  const [styleLoading, setStyleLoading] = useState(false)

  function changeBasemap(next: Basemap) {
    if (!map.current || next === basemap || styleLoading) return
    setStyleLoading(true)
    setBasemap(next)
    map.current.setStyle(BASEMAPS[next], { diff: false })
  }

  const [heatmapEnabled, setHeatmapEnabled] = useState(false)

  const [filters, setFilters] = useState<VesselFilters>({ ...DEFAULT_FILTERS })

  const playback = useReplayClock(
    replayData?.start_timestamp ?? START,
    replayData?.end_timestamp ?? END
  )
  const clock = streaming
    ? { ...playback, timestamp: replayData?.end_timestamp ?? 0 }
    : playback

  useEffect(() => {
    if (!streaming) return
    let stopped = false
    let timer = 0
    let socket: WebSocket
    function connect() {
      socket = new WebSocket(`ws://${window.location.hostname}:8000/api/stream/${mode}`)
      socket.onmessage = event => {
        if (stopped) return
        const data = JSON.parse(event.data)
        setStreamStatus(data.status)
        if (!data.replay) {
          setReplayData(null)
          setDetectionData(null)
          setCollisionData(null)
          setCoverage('')
          return
        }
        setReplayData(data.replay)
        setDetectionData(data.detections)
        setCollisionData(data.collisions)
        const stats = data.stats
        const labels: Record<string,string> = {
          collecting: 'collecting 30 min', type: 'awaiting supported type',
          weather: 'missing weather', geography: 'outside reference',
          quality: 'low quality', error: 'processing error',
        }
        const summary = Object.entries(labels).filter(([k]) => stats[k])
          .map(([k,v]) => stats[k] + ' ' + v)
        if (data.weather === false) summary.push('weather unavailable')
        setCoverage(['AI ' + data.detections.total_windows + '/' + data.replay.total_vessels,
          ...summary].join(' · '))
      }
      socket.onclose = event => {
        if (stopped || event.code === 1000) return
        setStreamStatus('Backend offline · retrying')
        setCoverage('')
        setReplayData(null)
        setDetectionData(null)
        setCollisionData(null)
        timer = window.setTimeout(connect, 4000)
      }
    }
    connect()
    return () => {
      stopped = true
      window.clearTimeout(timer)
      socket.close()
    }
  }, [streaming, mode])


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

  const activeCollisions = useMemo(
    () => getActiveCollisions(collisionData, clock.timestamp),
    [collisionData, clock.timestamp]
  )

  const mlRisks = activeCollisions.filter(a => a.learned)
  function handleSelectCollision(alert: CollisionAlert) {
    if (!map.current || !mapReady) return
    clock.pause()
    setFollowing(false)
    setFilters({ ...DEFAULT_FILTERS })
    const bounds = new maplibregl.LngLatBounds()
    for (const point of [alert.position_a, alert.position_b,
      alert.predicted_position_a, alert.predicted_position_b]) {
      bounds.extend(point)
    }
    map.current.fitBounds(bounds, {
      padding: { top: 100, bottom: 140, left: 330, right: 440 },
      maxZoom: 15,
      duration: 900,
    })
  }

  function handleSelectAlert(alert: MaritimeAlert) {
    if (!map.current || !mapReady || !replayData) return
    clock.pause()
    setFilters({ ...DEFAULT_FILTERS })
    setFollowing(false)
    setTrafficOpen(false)
    setCollisionOpen(false)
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

    instance.on('style.load', () => {
      setStyleRevision(value => value + 1)
      setStyleLoading(false)
    })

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
    if (streaming) return
    const controller = new AbortController()

    async function loadReplay() {
      try {
        const response = await fetch(
          `http://${window.location.hostname}:8000/api/${endpoint}`,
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
  }, [streaming, endpoint])

  // ==========================================
  // 3. LOAD HYBRID DETECTION RESULTS
  // ==========================================

  useEffect(() => {
    if (streaming) return
    const controller = new AbortController()

    if (!replayData) return

    async function loadDetections() {
      try {
        const response = await fetch(
          `http://${window.location.hostname}:8000/api/${endpoint}/detections`,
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
  }, [streaming, endpoint, replayData])

  useEffect(() => {
    if (!replayData) return
    if (streaming) return
    const controller = new AbortController()
    async function loadCollisions() {
      try {
        const response = await fetch(
          `http://${window.location.hostname}:8000/api/${endpoint}/collisions`,
          { signal: controller.signal }
        )
        if (!response.ok) throw new Error(`Collision HTTP ${response.status}`)
        const data: CollisionData = await response.json()
        if (!controller.signal.aborted) setCollisionData(data)
      } catch (error) {
        if (!controller.signal.aborted) setCollisionError(String(error))
      }
    }
    void loadCollisions()
    return () => controller.abort()
  }, [streaming, endpoint, replayData])

  // ==========================================
  // 4. FIT MAP TO REPLAY AREA
  // ==========================================

  useEffect(() => {
    if (streaming || !mapReady || !map.current || !replayData) return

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
  }, [streaming, mapReady, replayData])

  // ==========================================
  // 5. DYNAMIC COLORED TRAJECTORIES
  // ==========================================

  useEffect(() => {
    if (!mapReady || styleLoading || !map.current || !replayData) return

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
    styleRevision,
    styleLoading,
  ])

  // Index detections once; each observation enters the heatmap only
  // when its physical alert or completed AI window becomes available.
  const heatmapPoints = useMemo(() => {
    if (!heatmapEnabled || !replayData || !detectionData) return []
    const physical = new Set(detectionData.physical_results
      .filter(r => r.physical_anomaly)
      .map(r => JSON.stringify([r.vessel_id, r.trip_id, r.timestamp])))
    const windows = new Map<string, typeof detectionData.ai_windows>()
    for (const w of detectionData.ai_windows) {
      if (!w.ai_anomaly) continue
      const key = JSON.stringify([w.vessel_id, w.trip_id])
      const group = windows.get(key) ?? []
      group.push(w)
      windows.set(key, group)
    }
    const result: { availableAt: number; feature: Feature<Point> }[] = []
    for (const trajectory of replayData.trajectories) {
      const group = windows.get(JSON.stringify([trajectory.vessel_id, trajectory.trip_id])) ?? []
      for (const point of trajectory.points) {
        if (!Number.isFinite(point.longitude) || !Number.isFinite(point.latitude)) continue
        const key = JSON.stringify([trajectory.vessel_id, trajectory.trip_id, point.timestamp])
        let availableAt = physical.has(key) ? point.timestamp : Infinity
        for (const w of group) {
          if (point.timestamp >= w.start_timestamp && point.timestamp <= w.end_timestamp) {
            availableAt = Math.min(availableAt, Math.max(point.timestamp, w.available_at))
          }
        }
        if (Number.isFinite(availableAt)) result.push({ availableAt, feature: {
          type: 'Feature', geometry: { type: 'Point', coordinates: [point.longitude, point.latitude] },
          properties: {},
        } })
      }
    }
    return result
  }, [heatmapEnabled, replayData, detectionData])

  useEffect(() => {
    if (!mapReady || styleLoading || !map.current) return
    const instance = map.current
    const sourceId = 'anomaly-heatmap-source'
    const layerId = 'anomaly-heatmap'
    if (!heatmapEnabled) {
      if (instance.getLayer(layerId)) instance.removeLayer(layerId)
      if (instance.getSource(sourceId)) instance.removeSource(sourceId)
      return
    }
    const data: FeatureCollection<Point> = {
      type: 'FeatureCollection',
      features: heatmapPoints.filter(p => p.availableAt <= clock.timestamp).map(p => p.feature),
    }
    const source = instance.getSource(sourceId) as maplibregl.GeoJSONSource | undefined
    if (source) source.setData(data)
    else instance.addSource(sourceId, { type: 'geojson', data })
    if (!instance.getLayer(layerId)) {
      instance.addLayer({
        id: layerId, type: 'heatmap', source: sourceId,
        paint: {
          'heatmap-weight': 1,
          'heatmap-intensity': 1,
          'heatmap-radius': ['interpolate', ['linear'], ['zoom'], 5, 18, 12, 40, 18, 65],
          'heatmap-opacity': 0.8,
          'heatmap-color': ['interpolate', ['linear'], ['heatmap-density'],
            0, 'rgba(0,0,255,0)', 0.15, '#2563eb', 0.4, '#22d3ee',
            0.65, '#fde047', 0.85, '#f97316', 1, '#dc2626'],
        },
      }, instance.getLayer('replay-trajectory-lines') ? 'replay-trajectory-lines' : undefined)
    }
  }, [mapReady, heatmapEnabled, heatmapPoints, clock.timestamp, styleRevision, styleLoading])

  useEffect(() => {
    if (!mapReady || styleLoading || !map.current) return
    if (collisionOpen && collisionData) {
      updateCollisionLayers(map.current, activeCollisions)
    } else {
      removeCollisionLayers(map.current)
    }
  }, [mapReady, styleLoading, styleRevision, collisionOpen, collisionData, activeCollisions])

  // ==========================================
  // 6. UPDATE VESSELS AND POPUPS
  // ==========================================

  useEffect(() => {
    if (!mapReady || !map.current) return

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
          setTrafficOpen(false)
          setCollisionOpen(false)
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

      <div className={`sg-ui sg-${basemap}`}>
      <style>{`
        .sg-ui { color-scheme: dark; }
        .sg-light { color-scheme: light; }
        .sg-light [style*="background: rgb(15, 23, 42)"],
        .sg-light [style*="background-color: rgb(15, 23, 42)"] { background: #ffffff !important; }
        .sg-light [style*="background: rgb(30, 41, 59)"],
        .sg-light [style*="background-color: rgb(30, 41, 59)"] { background: #f1f5f9 !important; }
        .sg-light [style*="color: rgb(255, 255, 255)"],
        .sg-light [style*="color: rgb(226, 232, 240)"],
        .sg-light [style*="color: rgb(203, 213, 225)"],
        .sg-light [style*="color: rgb(148, 163, 184)"] { color: #334155 !important; }
        .sg-light [style*="color: rgb(56, 189, 248)"] { color: #0369a1 !important; }
        .sg-light [style*="border:"][style*="rgb(51, 65, 85)"],
        .sg-light [style*="border:"][style*="rgb(71, 85, 105)"] { border-color: #cbd5e1 !important; }
        .sg-light button, .sg-light input:not([type="range"]), .sg-light select { background: #f1f5f9; color: #334155; border-color: #cbd5e1; }
        .sg-light button[style*="background: rgb(2, 132, 199)"],
        .sg-light button[style*="background: rgb(3, 105, 161)"],
        .sg-light button[style*="background: rgb(7, 89, 133)"] { color: white !important; }
        .sg-light .recharts-cartesian-axis-tick-value { fill: #475569; }
        .sg-light .recharts-cartesian-grid line { stroke: #cbd5e1; }
        .sg-satellite > div[style*="position: fixed"] { background: rgba(15,23,42,.90) !important; backdrop-filter: blur(8px); }
        .sg-replay button { padding: 4px 12px !important; font-size: 12px; line-height: 1.2; min-height: 26px; }
        .sg-replay input[type="range"] { display: block; height: 14px; margin: 4px 0 0 !important; }
      `}</style>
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
        <Operations chart={map} ready={mapReady && !styleLoading} revision={styleRevision}
          mode={mode} now={clock.timestamp} vessels={allStates} alerts={alerts}
          risks={activeCollisions} data={replayData} detection={detectionData} status={streamStatus} />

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
            <option value="live">Live AIS · Piraeus</option>
            <option value="demo">Stream demo · recorded AIS</option>
          </select>
        </label>

        <label style={{ display: 'block', fontSize: 12, color: '#94a3b8', marginTop: 12 }}>
          MAP STYLE
          <select value={basemap} disabled={!mapReady || styleLoading}
            onChange={event => changeBasemap(event.target.value as Basemap)}
            style={{ display: 'block', width: '100%', marginTop: 6, padding: 8,
              background: '#1e293b', color: '#ffffff', border: '1px solid #475569', borderRadius: 6 }}>
            <option value="dark">Dark</option>
            <option value="light">Light</option>
            <option value="satellite">Satellite</option>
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
            {streaming ? (coverage.split(' · ')[0] || 'WAITING') : detectionData ? 'READY' : 'LOADING'}
          </span>
        </p>

        {error && (
          <p style={{ color: '#ef4444' }}>
            {error}
          </p>
        )}
      {streaming && <button type="button" onClick={() => {
        setTrafficOpen(false)
        setSelectedVesselId(null)
        setCollisionOpen(true)
        if (mlRisks.length) handleSelectCollision(mlRisks[0])
      }} style={{width:'100%',fontSize:12,background:mlRisks.length?'#9f321f':'#1e293b',
        border:'1px solid #64748b',borderRadius:6,color:'white',padding:8,marginBottom:10}}>
        ML close approaches · {mlRisks.length} ↗
        {mlRisks.length>0 && <div>{mlRisks[0].learned!.distance.toFixed(2)} NM in {Math.round(mlRisks[0].learned!.minutes*60)} s</div>}
      </button>}
      {streaming && <button type="button" onClick={()=>{
        setTrafficOpen(false)
        setSelectedVesselId(null)
        setCollisionOpen(true)
      }} style={{width:'100%',background:'#172536',color:'#e2e8f0',border:'1px solid #475569',
        padding:8,borderRadius:6,marginBottom:10,fontSize:12}}>
        Collision risks · {activeCollisions.length} ↗
        <div style={{display:'flex',justifyContent:'space-around',marginTop:6}}>
          {[3,5,15,30].map(n=><span key={n}>{n}m<br/><b>{activeCollisions.filter(a=>a.review?.stage===n).length}</b></span>)}
        </div>
      </button>}
      {streaming && <Forecast chart={map} ready={mapReady && !styleLoading}
        revision={styleRevision} vessels={visibleStates} live={mode === 'live'}
        timestamp={replayData?.end_timestamp ?? 0} status={streamStatus}
        selected={selectedVesselId} filterKey={JSON.stringify(filters)} />}
      <VesselFilterPanel
        filters={filters}
        onChange={setFilters}
        visibleCount={visibleStates.length}
        totalCount={activeVessels}
      />
      <button
        type="button"
        aria-pressed={heatmapEnabled}
        disabled={!mapReady || !detectionData}
        onClick={() => setHeatmapEnabled(value => !value)}
        style={{ width: '100%', marginTop: 12, padding: 9,
          background: heatmapEnabled ? '#0369a1' : '#1e293b',
          color: '#fff', border: '1px solid #475569', borderRadius: 6 }}
      >
        Anomaly Heatmap: {heatmapEnabled ? 'ON' : 'OFF'}
      </button>
      {heatmapEnabled && (
        <div style={{ marginTop: 8, fontSize: 11, color: '#cbd5e1' }}>
          <div style={{ height: 7, borderRadius: 4, background: 'linear-gradient(to right, #2563eb, #22d3ee, #fde047, #dc2626)' }} />
          <div style={{ display: 'flex', justifyContent: 'space-between' }}><span>Low density</span><span>High density</span></div>
          All vessels · cumulative detected observations
        </div>
      )}
      <button
        type="button"
        aria-pressed={trafficOpen}
        disabled={!replayData}
        onClick={() => {
          setTrafficOpen(value => !value)
          setCollisionOpen(false)
          setFollowing(false)
          setSelectedVesselId(null)
        }}
        style={{ width: '100%', marginTop: 8, padding: 9,
          background: trafficOpen ? '#0369a1' : '#1e293b',
          color: '#ffffff', border: '1px solid #475569', borderRadius: 6 }}
      >
        Traffic Analytics: {trafficOpen ? 'ON' : 'OFF'}
      </button>
      <button
        type="button"
        aria-pressed={collisionOpen}
        disabled={!collisionData || !mapReady || styleLoading}
        onClick={() => {
          setCollisionOpen(value => !value)
          setTrafficOpen(false)
          setFollowing(false)
          setSelectedVesselId(null)
          setFilters({ ...DEFAULT_FILTERS })
        }}
        style={{ width: '100%', marginTop: 8, padding: 9,
          background: collisionOpen ? '#0369a1' : '#1e293b',
          color: '#ffffff', border: '1px solid #475569', borderRadius: 6 }}
      >
        Collision Risks: {collisionData ? activeCollisions.length : '…'}
        {collisionOpen ? ' · ON' : ' · OFF'}
      </button>
      {collisionError && <p style={{ color: '#ef4444', fontSize: 12 }}>{collisionError}</p>}
      {collisionOpen && <p style={{ fontSize: 11, color: '#94a3b8' }}>
        Dashed paths: predicted motion · All vessels · Illustrative risk zones
      </p>}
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

      {collisionOpen && collisionData ? (
        <CollisionPanel
          alerts={activeCollisions}
          light={basemap === 'light'}
          onClose={() => setCollisionOpen(false)}
          onSelectAlert={handleSelectCollision}
        />
      ) : trafficOpen && replayData ? (
        <TrafficPanel
          replayData={replayData}
          detectionData={detectionData}
          timestamp={clock.timestamp}
          light={basemap === 'light'}
          onClose={() => setTrafficOpen(false)}
        />
      ) : selectedVesselId && replayData ? (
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

      <div className="sg-replay"
        style={{
          position: 'fixed',
          bottom: 10,
          left: '50%',
          transform: 'translateX(-50%)',
          width: 'min(650px, 85vw)',
          boxSizing: 'border-box',
          fontSize: 12,
          background: '#0f172a',
          border: '1px solid #334155',
          borderRadius: 10,
          padding: '8px 12px',
          color: '#ffffff',
          zIndex: 10,
          boxShadow: '0 8px 30px #00000066',
        }}
      >
        {streaming ? <section aria-live="polite" style={{lineHeight:1.7}}>
          <strong style={{color:mode === 'live' ? '#5eead4' : '#7dd3fc'}}>
            {mode === 'live' ? 'LIVE · PIRAEUS' : 'STREAM DEMO'}
          </strong>
          <span style={{marginLeft:12}}>{streamStatus}</span>
          {replayData && <time style={{float:'right'}}>
            {new Date(clock.timestamp*1000).toISOString().slice(0,19).replace('T',' ')} UTC
          </time>}
          <div style={{color:'#cbd5e1'}}>{coverage}</div>
          {mode === 'live' && <div style={{color:'#fbbf24'}}>Experimental estimates · Weather by <a style={{color:'inherit'}} href="https://open-meteo.com/">Open-Meteo</a></div>}
        </section> : <>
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
            marginTop: 4,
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
            gap: 6,
            marginTop: 4,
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
              padding: '4px 16px',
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
        </>}
      </div>
      </div>
    </>
  )
}

export default App
