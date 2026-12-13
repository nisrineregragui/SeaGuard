import type { ReplayData } from './replayEngine'
import type { DetectionData } from './detectionEngine'
import { getTrafficStatistics } from './trafficAnalytics'

interface Props {
  replayData: ReplayData
  detectionData: DetectionData | null
  timestamp: number
  light: boolean
  onClose: () => void
}

export default function TrafficPanel({
  replayData,
  detectionData,
  timestamp,
  light,
  onClose,
}: Props) {
  const stats = getTrafficStatistics(
    replayData,
    detectionData,
    timestamp
  )

  const theme = {
    background: light ? '#ffffff' : '#0f172a',
    card: light ? '#f1f5f9' : '#1e293b',
    text: light ? '#0f172a' : '#ffffff',
    muted: light ? '#64748b' : '#94a3b8',
    border: light ? '#cbd5e1' : '#334155',
    accent: light ? '#0369a1' : '#38bdf8',
  }

  const metrics = [
    {
      label: 'Active vessels',
      value: stats.activeVessels,
      color: theme.accent,
    },
    {
      label: 'Flagged vessels',
      value: detectionData ? stats.flaggedVessels : '—',
      color: '#ef4444',
    },
    {
      label: 'Average speed',
      value: `${stats.averageSpeed.toFixed(1)} kn`,
      color: theme.accent,
    },
    {
      label: 'Total alerts',
      value: detectionData ? stats.totalAlerts : '—',
      color: '#d97706',
    },
    {
      label: 'Flagged vessel rate',
      value: detectionData
        ? `${stats.anomalyRate.toFixed(1)}%`
        : '—',
      color: '#ef4444',
    },
    {
      label: 'Total fleet',
      value: stats.totalVessels,
      color: theme.accent,
    },
  ]

  function renderDistribution(
    data: Record<string, number>,
    total: number,
    color: string
  ) {
    if (!Object.keys(data).length) {
      return (
        <p style={{ color: theme.muted, fontSize: 12 }}>
          No data available
        </p>
      )
    }

    return Object.entries(data)
      .sort((a, b) => b[1] - a[1])
      .map(([name, count]) => (
        <div key={name} style={{ marginBottom: 12 }}>
          <div style={{
            display: 'flex',
            justifyContent: 'space-between',
            fontSize: 12,
            marginBottom: 5,
          }}>
            <span>{name.replace(/_/g, ' ')}</span>
            <strong>{count}</strong>
          </div>

          <div style={{
            height: 7,
            background: theme.border,
            borderRadius: 6,
            overflow: 'hidden',
          }}>
            <div style={{
              width: `${total ? count / total * 100 : 0}%`,
              height: '100%',
              background: color,
              borderRadius: 6,
              transition: 'width 0.2s',
            }} />
          </div>
        </div>
      ))
  }

  return (
    <div style={{
      position: 'fixed',
      top: 20,
      right: 65,
      width: 'min(360px, 80vw)',
      maxHeight: '75vh',
      overflowY: 'auto',
      boxSizing: 'border-box',
      background: theme.background,
      color: theme.text,
      border: `1px solid ${theme.border}`,
      borderRadius: 12,
      padding: 16,
      zIndex: 20,
      textAlign: 'left',
      boxShadow: '0 8px 30px #00000033',
      scrollbarWidth: 'thin',
    }}>

      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
      }}>
        <strong style={{ color: theme.accent }}>
          TRAFFIC ANALYTICS
        </strong>

        <button
          onClick={onClose}
          aria-label="Close traffic analytics"
          style={{
            background: theme.card,
            color: theme.text,
            border: `1px solid ${theme.border}`,
            padding: '4px 10px',
            cursor: 'pointer',
          }}
        >
          ×
        </button>
      </div>

      <p style={{
        color: theme.muted,
        fontSize: 12,
      }}>
        Fleet-wide maritime statistics
      </p>

      <div style={{
        display: 'grid',
        gridTemplateColumns: '1fr 1fr',
        gap: 10,
      }}>
        {metrics.map(metric => (
          <div key={metric.label} style={{
            background: theme.card,
            borderRadius: 8,
            padding: 12,
          }}>
            <div style={{
              fontSize: 11,
              color: theme.muted,
            }}>
              {metric.label}
            </div>

            <div style={{
              fontSize: 23,
              fontWeight: 700,
              color: metric.color,
              marginTop: 5,
            }}>
              {metric.value}
            </div>
          </div>
        ))}
      </div>

      <h4 style={{ color: theme.accent }}>
        Fleet composition
      </h4>

      {renderDistribution(
        stats.fleetComposition,
        stats.activeVessels,
        theme.accent
      )}

      <hr style={{
        border: 0,
        borderTop: `1px solid ${theme.border}`,
        margin: '20px 0',
      }} />

      <h4 style={{ color: theme.accent }}>
        Alert distribution
      </h4>

      {renderDistribution(
        stats.anomalyDistribution,
        stats.totalAlerts,
        '#ef4444'
      )}

      <p style={{
        fontSize: 11,
        color: theme.muted,
        marginTop: 20,
      }}>
        Statistics are updated according to replay time.
        Alerts represent detections, not confirmed incidents.
      </p>
    </div>
  )
}
