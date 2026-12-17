import {
  DEFAULT_FILTERS,
} from './vesselFilters'

import type {
  VesselFilters,
} from './vesselFilters'

interface VesselFilterPanelProps {
  filters: VesselFilters
  onChange: (filters: VesselFilters) => void
  visibleCount: number
  totalCount: number
}

export default function VesselFilterPanel({
  filters,
  onChange,
  visibleCount,
  totalCount,
}: VesselFilterPanelProps) {

  const inputStyle = {
    width: '100%',
    boxSizing: 'border-box' as const,
    padding: '9px 12px',
    background: '#1e293b',
    color: '#e2e8f0',
    border: '1px solid #475569',
    borderRadius: 6,
    marginTop: 6,
    marginBottom: 12,
    fontSize: 13,
  }

  return (
    <div style={{
      marginTop: 16,
      paddingTop: 15,
      borderTop: '1px solid #334155',
      textAlign: 'left',
    }}>

      <strong style={{ color: '#38bdf8' }}>
        VESSEL FILTERS
      </strong>

      <p style={{
        color: '#94a3b8',
        fontSize: 12,
      }}>
        Showing {visibleCount} / {totalCount} active vessels
      </p>

      {/* Search */}

      <label style={{ fontSize: 12 }}>
        SEARCH VESSEL

        <input
          type="text"
          placeholder="Enter vessel ID..."
          value={filters.search}
          onChange={event =>
            onChange({
              ...filters,
              search: event.target.value,
            })
          }
          style={inputStyle}
        />
      </label>

      {/* Vessel type */}

      <label style={{ fontSize: 12 }}>
        VESSEL TYPE

        <select
          value={filters.vesselType}
          onChange={event =>
            onChange({
              ...filters,
              vesselType: event.target.value,
            })
          }
          style={inputStyle}
        >
          <option value="all">All vessel types</option>
          <option value="cargo">Cargo</option>
          <option value="tanker">Tanker</option>
          <option value="passenger">Passenger</option>
          <option value="tug">Tug</option>
          <option value="high speed">High speed</option>
          <option value="other">Other</option>
          <option value="unknown">Unknown</option>
        </select>
      </label>

      {/* Detection status */}

      <label style={{ fontSize: 12 }}>
        DETECTION STATUS

        <select
          value={filters.status}
          onChange={event =>
            onChange({
              ...filters,
              status: event.target.value as VesselFilters['status'],
            })
          }
          style={inputStyle}
        >
          <option value="all">All statuses</option>
          <option value="anomaly">Anomaly detected</option>
          <option value="normal">No anomaly detected</option>
          <option value="pending">Incomplete evaluation</option>
        </select>
      </label>

      {/* Reset */}

      <button
        onClick={() =>
          onChange({ ...DEFAULT_FILTERS })
        }
        style={{
          width: '100%',
          background: '#1e293b',
          color: '#94a3b8',
          border: '1px solid #475569',
          fontSize: 12,
          padding: 8,
        }}
      >
        Reset filters
      </button>

    </div>
  )
}