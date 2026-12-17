import {
  COLLISION_COLORS,
  getCollisionStatistics,
} from "./collisionEngine";

import type { CollisionAlert } from "./collisionEngine";

interface Props {
  alerts: CollisionAlert[];
  light: boolean;
  onClose: () => void;
  onSelectAlert: (alert: CollisionAlert) => void;
}

export default function CollisionPanel({
  alerts,
  light,
  onClose,
  onSelectAlert,
}: Props) {
  const stats = getCollisionStatistics(alerts);

  const background = light ? "#ffffff" : "#0f172a";
  const cardBackground = light ? "#f1f5f9" : "#1e293b";
  const textColor = light ? "#0f172a" : "#f8fafc";
  const mutedColor = light ? "#64748b" : "#94a3b8";
  const borderColor = light ? "#e2e8f0" : "#334155";

  return (
    <div
      style={{
        position: "absolute",
        top: 20,
        right: 65,
        width: "min(360px, 80vw)",
        maxHeight: "75vh",
        overflowY: "auto",
        background,
        color: textColor,
        border: `1px solid ${borderColor}`,
        borderRadius: 12,
        padding: 16,
        zIndex: 10,
        boxShadow: "0 8px 30px rgba(0,0,0,0.2)",
      }}
    >
      {/* Header */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: 16,
        }}
      >
        <div>
          <h3 style={{ margin: 0 }}>
            Collision Risks
          </h3>

          <small style={{ color: mutedColor }}>
            Closest approach · CPA / TCPA
          </small>
        </div>

        <button
          onClick={onClose}
          style={{
            background: "transparent",
            border: "none",
            color: textColor,
            cursor: "pointer",
            fontSize: 22,
          }}
        >
          ×
        </button>
      </div>

      {/* Statistics */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(3, 1fr)",
          gap: 8,
          marginBottom: 16,
        }}
      >
        {(["critical", "high", "warning"] as const).map(
          (level) => (
            <div
              key={level}
              style={{
                background: cardBackground,
                borderRadius: 8,
                padding: 12,
                textAlign: "center",
                borderTop: `3px solid ${COLLISION_COLORS[level]}`,
              }}
            >
              <div
                style={{
                  fontSize: 24,
                  fontWeight: 700,
                  color: COLLISION_COLORS[level],
                }}
              >
                {stats[level]}
              </div>

              <small style={{ color: mutedColor }}>
                {level.toUpperCase()}
              </small>
            </div>
          )
        )}
      </div>

      <div
        style={{
          fontSize: 13,
          color: mutedColor,
          marginBottom: 16,
        }}
      >
        {stats.total} active risky pairs ·{" "}
        {stats.vesselsAtRisk} vessels involved
      </div>

      {/* Empty state */}
      {alerts.length === 0 && (
        <div
          style={{
            background: cardBackground,
            padding: 24,
            borderRadius: 8,
            textAlign: "center",
          }}
        >
          <div
            style={{
              color: "#16a34a",
              fontSize: 28,
            }}
          >
            ✓
          </div>

          <strong>No active collision alerts</strong>

          <p
            style={{
              color: mutedColor,
              fontSize: 12,
              marginBottom: 0,
            }}
          >
            No dangerous encounters detected in the
            available AIS data.
          </p>
        </div>
      )}

      {/* Collision alerts */}
      {alerts.map((alert) => (
        <div
          key={alert.pair_id}
          onClick={() => onSelectAlert(alert)}
          style={{
            background: cardBackground,
            borderLeft: `4px solid ${
              COLLISION_COLORS[alert.risk_level]
            }`,
            borderRadius: 8,
            padding: 12,
            marginBottom: 10,
            cursor: "pointer",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: 10,
            }}
          >
            <strong
              style={{
                color: COLLISION_COLORS[alert.risk_level],
                fontSize: 12,
              }}
            >
              {alert.risk_level.toUpperCase()}
            </strong>

            <small style={{ color: mutedColor }}>
              {alert.alert_type === "dangerous_proximity"
                ? "Dangerous proximity"
                : "Collision risk"}
            </small>
          </div>

          <div
            style={{
              fontWeight: 600,
              fontSize: 13,
              marginBottom: 12,
            }}
          >
            {alert.vessel_a} ↔ {alert.vessel_b}
            {alert.review && <div style={{fontSize:12,fontWeight:400,lineHeight:1.6,marginTop:6}}>
              <strong>Encounter window ≤ {alert.review.stage} min · {alert.review.labels.join(' / ')}</strong>
              <div>{alert.speed_a.toFixed(1)} / {alert.speed_b.toFixed(1)} kn · {alert.review.closing>=0 ? 'Closing' : 'Separating'} at {Math.abs(alert.review.closing).toFixed(1)} kn</div>
              <div>Constant course · 0.5 NM entry {alert.review.entry==null ? 'not projected within 30 min' : alert.review.entry===0 ? 'already inside' : 'in '+alert.review.entry.toFixed(1)+' min'}</div>
              <div>Response profile A / B · {alert.review.required.map(n=>n==null?'unknown':n.toFixed(1)+' min').join(' / ')}</div>
              {alert.review.margin!=null && <div>Profile margin · {alert.review.margin.toFixed(1)} min</div>}
              {alert.review.flags.map(flag=><div key={flag} style={{color:light?'#92400e':'#fbbf24'}}>{flag}</div>)}
            </div>}
            {alert.learned && <div style={{color:'#a78bfa',marginTop:6}}>
              {alert.learned.method} · {alert.learned.distance.toFixed(2)} NM in {Math.round(alert.learned.minutes*60)} s
            </div>}
            {alert.physical && <div style={{fontWeight:400,marginTop:4}}>
              Constant course · {alert.physical.level} · {alert.physical.distance.toFixed(2)} NM
              {alert.physical.minutes != null && ' in '+alert.physical.minutes.toFixed(1)+' min'}
            </div>}
            <div style={{fontSize:11,fontWeight:400,marginTop:4}}>Shown below · {alert.method ?? 'Constant course'}</div>
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(3, 1fr)",
              gap: 8,
            }}
          >
            <div>
              <small style={{ color: mutedColor }}>
                Distance
              </small>

              <div style={{ fontWeight: 600 }}>
                {alert.current_distance_nm.toFixed(2)} NM
              </div>
            </div>

            <div>
              <small style={{ color: mutedColor }}>
                CPA
              </small>

              <div style={{ fontWeight: 600 }}>
                {alert.cpa_nm.toFixed(2)} NM
              </div>
            </div>

            <div>
              <small style={{ color: mutedColor }}>
                TCPA
              </small>

              <div style={{ fontWeight: 600 }}>
                {alert.tcpa_minutes !== null
                  ? `${alert.tcpa_minutes.toFixed(1)} min`
                  : "N/A"}
              </div>
            </div>
          </div>

          <div
            style={{
              color: mutedColor,
              fontSize: 11,
              marginTop: 12,
            }}
          >
            Click to locate vessels on map →
          </div>
        </div>
      ))}
    </div>
  );
}