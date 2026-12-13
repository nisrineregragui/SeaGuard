import type { MaritimeAlert } from './alertEngine'

interface AlertPanelProps {
  alerts: MaritimeAlert[]
  onSelectAlert: (alert: MaritimeAlert) => void
}

export default function AlertPanel({
  alerts,
  onSelectAlert,
}: AlertPanelProps) {

  return (
    <div style={{
      position: 'fixed',
      top: 20,
      right: 65,
      width: 320,
      maxHeight: '65vh',
      background: '#0f172a',
      border: '1px solid #334155',
      borderRadius: 12,
      color: '#e2e8f0',
      zIndex: 10,
      overflow: 'hidden',
      textAlign: 'left',
      boxShadow: '0 8px 30px #00000066',
    }}>

      {/* Header */}
      <div style={{
        padding: 16,
        borderBottom: '1px solid #334155',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
      }}>
        <strong style={{ color: '#38bdf8' }}>
          LIVE ANOMALY ALERTS
        </strong>

        <span style={{
          background: '#7f1d1d',
          color: '#fca5a5',
          padding: '4px 10px',
          borderRadius: 20,
          fontSize: 12,
        }}>
          {alerts.length}
        </span>
      </div>

      {/* Alerts list */}
      <div style={{
        maxHeight: '55vh',
        overflowY: 'auto',
        padding: 12,
      }}>

        {alerts.length === 0 && (
          <div style={{
            padding: 20,
            textAlign: 'center',
            color: '#94a3b8',
            fontSize: 13,
          }}>
            No anomalies detected yet.
          </div>
        )}

        {alerts.map(alert => (
          <button
            key={alert.id}
            onClick={() => onSelectAlert(alert)}
            style={{
              display: 'block',
              width: '100%',
              textAlign: 'left',
              background: '#1e293b',
              border: '1px solid #334155',
              borderLeft: '4px solid #ef4444',
              borderRadius: 8,
              padding: 12,
              marginBottom: 10,
              color: '#e2e8f0',
              cursor: 'pointer',
              overflowWrap: 'anywhere',
            }}
          >

            <div style={{
              display: 'flex',
              justifyContent: 'space-between',
              gap: 8,
            }}>
              <strong style={{
                color: '#f87171',
                fontSize: 13,
              }}>
                {alert.type}
              </strong>

              <small style={{ color: '#94a3b8' }}>
                {new Date(alert.timestamp * 1000)
                  .toISOString()
                  .slice(11, 19)}
              </small>
            </div>

            <div style={{
              marginTop: 8,
              fontSize: 12,
            }}>
              Vessel #{alert.vesselId}
            </div>

            <div style={{
              display: 'flex',
              gap: 8,
              marginTop: 10,
              alignItems: 'center',
            }}>
              <span style={{
                background: alert.source === 'ai'
                  ? '#312e81'
                  : '#164e63',
                color: alert.source === 'ai'
                  ? '#c4b5fd'
                  : '#67e8f9',
                padding: '3px 8px',
                borderRadius: 5,
                fontSize: 11,
              }}>
                {alert.source === 'ai'
                  ? 'TRANSFORMER'
                  : 'PHYSICAL RULES'}
              </span>

              {alert.score !== null && (
                <small>
                  Score: {alert.score.toFixed(3)}
                </small>
              )}
            </div>

            {alert.features.length > 0 && (
              <div style={{
                marginTop: 8,
                fontSize: 11,
                color: '#94a3b8',
              }}>
                Features: {alert.features.join(', ')}
              </div>
            )}

          </button>
        ))}
      </div>
    </div>
  )
}