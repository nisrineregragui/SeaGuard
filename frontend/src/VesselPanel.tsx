import { useState } from 'react'

import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from 'recharts'

import type { ReplayData } from './replayEngine'
import type { DetectionData } from './detectionEngine'

import {
  getNavigationHistory,
  getScoreHistory,
} from './vesselAnalytics'

import { getVesselStates } from './replayEngine'
import { getPointDetection } from './detectionEngine'
import { getAlerts } from './alertEngine'

interface VesselPanelProps {
  vesselId: string
  replayData: ReplayData
  detectionData: DetectionData | null
  timestamp: number
  onClose: () => void
  following: boolean
  onToggleFollow: () => void
}

type Tab = 'overview' | 'analytics' | 'anomalies'

export default function VesselPanel({
  vesselId,
  replayData,
  detectionData,
  timestamp,
  onClose,
  following,
  onToggleFollow,
}: VesselPanelProps) {

  const [tab, setTab] = useState<Tab>('overview')

  const vessel = getVesselStates(
    replayData.trajectories,
    timestamp
  ).find(v => v.vessel_id === vesselId)

  const navigation = getNavigationHistory(
    replayData,
    vesselId,
    timestamp
  )

  const scores = detectionData
    ? getScoreHistory(
        detectionData,
        vesselId,
        timestamp
      )
    : []

  const alerts = detectionData
    ? getAlerts(detectionData, timestamp).filter(
        alert => alert.vesselId === vesselId
      )
    : []

  const detection = vessel && detectionData
    ? getPointDetection(
        detectionData,
        vesselId,
        vessel.trip_id,
        vessel.timestamp,
        timestamp
      )
    : null

  const trajectory = replayData.trajectories.find(
    t => t.vessel_id === vesselId &&
      (!vessel || t.trip_id === vessel.trip_id)
  ) as (
    ReplayData['trajectories'][number] & {
      vessel_type?: string
    }
  ) | undefined

  const status = !vessel
    ? 'INACTIVE'
    : detection?.isAnomaly
      ? 'ANOMALY DETECTED'
      : detection?.source === 'none'
        ? 'NO ANOMALY DETECTED'
        : 'EVALUATION PENDING'

  const statusColor = detection?.isAnomaly
    ? '#ef4444'
    : detection?.source === 'none'
      ? '#22c55e'
      : '#94a3b8'

  const metrics = [
    {
      label: 'Speed',
      value: vessel
        ? `${vessel.speed.toFixed(2)} kn`
        : 'N/A',
    },
    {
      label: 'Course',
      value: vessel
        ? `${vessel.course.toFixed(1)}°`
        : 'N/A',
    },
    {
      label: 'Latitude',
      value: vessel?.latitude.toFixed(5) ?? 'N/A',
    },
    {
      label: 'Longitude',
      value: vessel?.longitude.toFixed(5) ?? 'N/A',
    },
    {
      label: 'Regime',
      value: detection?.regime ?? 'Pending',
    },
    {
      label: 'AI Score',
      value: detection?.aiScore?.toFixed(4) ?? 'Pending',
    },
  ]

  return (
    <div style={{
      position: 'fixed',
      top: 20,
      right: 65,
      width: 'min(420px, 85vw)',
      maxHeight: '75vh',
      overflowY: 'auto',
      background: '#0f172a',
      border: '1px solid #334155',
      borderRadius: 14,
      padding: 18,
      color: '#e2e8f0',
      zIndex: 20,
      textAlign: 'left',
      boxShadow: '0 8px 30px #00000088',
    }}>

      {/* Header */}

      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
      }}>
        <div>
          <h3 style={{
            color: '#38bdf8',
            margin: 0,
          }}>
            Vessel #{vesselId}
          </h3>

          <small style={{ color: '#94a3b8' }}>
            {trajectory?.vessel_type ?? 'AIS Vessel'}
          </small>
        </div>

        <button onClick={onClose}>
          ✕
        </button>
      </div>

      <p style={{
        color: statusColor,
        fontWeight: 'bold',
        fontSize: 13,
      }}>
        {status}
      </p>

      <button
        onClick={onToggleFollow}
        disabled={!vessel && !following}
        style={{
          width: '100%',
          padding: 10,
          marginBottom: 15,
          borderRadius: 8,
          background: following ? '#075985' : '#1e293b',
          border: '1px solid #38bdf8',
          color: '#38bdf8',
          fontWeight: 'bold',
          cursor: 'pointer',
        }}
      >
        {following ? 'Stop Following' : 'Follow Vessel'}
      </button>

      {/* Tabs */}

      <div style={{
        display: 'flex',
        gap: 6,
        marginBottom: 20,
      }}>
        {(['overview', 'analytics', 'anomalies'] as Tab[])
          .map(item => (
            <button
              key={item}
              onClick={() => setTab(item)}
              style={{
                flex: 1,
                fontSize: 12,
                padding: 10,
                background: tab === item
                  ? '#0284c7'
                  : '#1e293b',
                color: '#ffffff',
              }}
            >
              {item.toUpperCase()}
            </button>
          ))}
      </div>

      {/* Overview */}

      {tab === 'overview' && (
        <>
          <div style={{
            display: 'grid',
            gridTemplateColumns: '1fr 1fr',
            gap: 10,
          }}>
            {metrics.map(metric => (
              <div
                key={metric.label}
                style={{
                  background: '#1e293b',
                  borderRadius: 8,
                  padding: 12,
                }}
              >
                <small style={{ color: '#94a3b8' }}>
                  {metric.label}
                </small>

                <div style={{
                  marginTop: 6,
                  fontWeight: 'bold',
                  color: '#38bdf8',
                  overflowWrap: 'anywhere',
                }}>
                  {metric.value}
                </div>
              </div>
            ))}
          </div>

          <p>
            Detection source: {detection?.source ?? 'Pending'}
          </p>

          <p>
            Dominant feature: {
              detection?.dominantFeature ?? 'Pending'
            }
          </p>

          <p>
            Available observations: {navigation.length}
          </p>

          <p>
            Total grouped alerts: {alerts.length}
          </p>
        </>
      )}

      {/* Analytics */}

      {tab === 'analytics' && (
        <>
          {[
            {
              title: 'Speed (knots)',
              key: 'speed',
              color: '#38bdf8',
            },
            {
              title: 'Course (degrees)',
              key: 'course',
              color: '#22c55e',
            },
            {
              title: 'Acceleration (knots/s)',
              key: 'acceleration',
              color: '#f59e0b',
            },
          ].map(chart => (
            <div
              key={chart.key}
              style={{ marginBottom: 22 }}
            >
              <h4 style={{
                color: '#cbd5e1',
                marginBottom: 10,
              }}>
                {chart.title}
              </h4>

              <ResponsiveContainer width="100%" height={170}>
                <LineChart data={navigation}>
                  <CartesianGrid
                    stroke="#334155"
                    strokeDasharray="3 3"
                  />

                  <XAxis
                    dataKey="timestamp"
                    type="number"
                    domain={['dataMin', 'dataMax']}
                    tickFormatter={value =>
                      new Date(value * 1000)
                        .toISOString()
                        .slice(11, 16)
                    }
                    stroke="#94a3b8"
                    fontSize={10}
                  />

                  <YAxis
                    stroke="#94a3b8"
                    fontSize={10}
                    domain={
                      chart.key === 'course'
                        ? [0, 360]
                        : ['auto', 'auto']
                    }
                  />

                  <Tooltip
                    labelFormatter={value =>
                      new Date(Number(value) * 1000)
                        .toISOString()
                        .slice(11, 19) + ' UTC'
                    }
                    contentStyle={{
                      background: '#0f172a',
                      border: '1px solid #475569',
                      color: '#ffffff',
                    }}
                  />

                  <Line
                    type="linear"
                    dataKey={chart.key}
                    stroke={chart.color}
                    strokeWidth={2}
                    dot={false}
                    connectNulls={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ))}

          <h4>AI Anomaly Score</h4>

          {scores.length === 0 ? (
            <p style={{ color: '#94a3b8' }}>
              Waiting for completed AI windows...
            </p>
          ) : (
            <ResponsiveContainer width="100%" height={190}>
              <LineChart data={scores}>

                <CartesianGrid
                  stroke="#334155"
                  strokeDasharray="3 3"
                />

                <XAxis
                  dataKey="timestamp"
                  type="number"
                  domain={['dataMin', 'dataMax']}
                  tickFormatter={value =>
                    new Date(value * 1000)
                      .toISOString()
                      .slice(11, 16)
                  }
                  stroke="#94a3b8"
                  fontSize={10}
                />

                <YAxis
                  stroke="#94a3b8"
                  fontSize={10}
                  domain={[
                    0,
                    (dataMax: number) => Math.max(1.2, dataMax),
                  ]}
                />

                <Tooltip
                  labelFormatter={value =>
                    new Date(Number(value) * 1000)
                      .toISOString()
                      .slice(11, 19) + ' UTC'
                  }
                  contentStyle={{
                    background: '#0f172a',
                    border: '1px solid #475569',
                    color: '#ffffff',
                  }}
                />

                <ReferenceLine
                  y={1}
                  stroke="#ef4444"
                  strokeDasharray="5 5"
                  label={{
                    value: 'Threshold',
                    fill: '#ef4444',
                    fontSize: 10,
                  }}
                />

                <Line
                  type="linear"
                  dataKey="score"
                  stroke="#a78bfa"
                  strokeWidth={2}
                  dot={{ r: 3 }}
                  isAnimationActive={false}
                />

              </LineChart>
            </ResponsiveContainer>
          )}
        </>
      )}

      {/* Anomalies */}

      {tab === 'anomalies' && (
        <>
          <h4>Detected anomalies ({alerts.length})</h4>

          {alerts.length === 0 && (
            <p style={{ color: '#94a3b8' }}>
              No anomalies detected yet.
            </p>
          )}

          {alerts.map(alert => (
            <div
              key={alert.id}
              style={{
                background: '#1e293b',
                borderLeft: '4px solid #ef4444',
                borderRadius: 8,
                padding: 12,
                marginBottom: 10,
              }}
            >
              <strong style={{ color: '#f87171' }}>
                {alert.type}
              </strong>

              <p style={{ fontSize: 12 }}>
                {new Date(alert.timestamp * 1000)
                  .toISOString()
                  .slice(11, 19)} UTC
              </p>

              <small style={{ color: '#94a3b8' }}>
                Source: {
                  alert.source === 'ai'
                    ? 'Transformer'
                    : 'Physical rules'
                }
              </small>

              {alert.score !== null && (
                <p style={{ fontSize: 12 }}>
                  Score: {alert.score.toFixed(4)}
                </p>
              )}

              {alert.features.length > 0 && (
                <p style={{ fontSize: 12 }}>
                  Features: {alert.features.join(', ')}
                </p>
              )}
            </div>
          ))}
        </>
      )}

    </div>
  )
}