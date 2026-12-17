import { useEffect, useRef, useState } from 'react'
import type { RefObject } from 'react'
import type { Map as ChartMap, GeoJSONSource } from 'maplibre-gl'
import type { VesselState } from './replayEngine'
import { projections } from './forecast'

interface Props {
  chart: RefObject<ChartMap | null>
  ready: boolean
  revision: number
  vessels: VesselState[]
  timestamp: number
  live: boolean
  status: string
  selected: string | null
  filterKey: string
}

export default function Forecast({chart,ready,revision,vessels,timestamp,live,status,selected,filterKey}:Props) {
  const tracks = useRef(new Map<string,VesselState>())
  const [compare,setCompare] = useState(false)
  const [minutes,setMinutes] = useState(3)
  const [counts,setCounts] = useState({moving:0,estimated:0,learned:0})
  const previous = useRef(0)
  useEffect(() => { tracks.current.clear() }, [filterKey])
  useEffect(() => {
    if (timestamp && timestamp < previous.current) tracks.current.clear()
    if (timestamp) previous.current = timestamp
    for (const v of vessels) tracks.current.set(v.vessel_id,v)
  },[timestamp,vessels,filterKey])
  useEffect(() => {
    const map = chart.current
    if (!ready || !map) return
    function draw() {
      if (!map || !map.getStyle()) return
      const now = live ? Date.now()/1000 : timestamp
      const disconnected = live && (status !== 'AIS connected' || now-timestamp > 15)
      const {data,moving,estimated,learned} = projections(tracks.current,now,minutes,disconnected,selected,compare)
      setCounts(old => old.moving===moving && old.estimated===estimated && old.learned===learned ? old : {moving,estimated,learned})
      const source = map.getSource<GeoJSONSource>('forecast')
      if (source) {
        source.setData(data)
        return
      }
      map.addSource('forecast',{type:'geojson',data})
      map.addLayer({id:'forecast-path',type:'line',source:'forecast',
        filter:['==',['geometry-type'],'LineString'],
        paint:{'line-color':['get','color'],'line-width':['get','width'],'line-dasharray':[3,2]}})
      map.addLayer({id:'forecast-points',type:'circle',source:'forecast',
        filter:['==',['geometry-type'],'Point'],
        paint:{'circle-radius':['case',['==',['get','kind'],'tip'],4,3],
          'circle-color':['case',['==',['get','kind'],'tip'],'#0f172a',['get','color']],
          'circle-stroke-color':['get','color'],'circle-stroke-width':1.5}})
    }
    draw()
    if (live && minutes) {
      const timer = window.setInterval(draw,1000)
      return () => window.clearInterval(timer)
    }
  },[chart,ready,revision,vessels,timestamp,live,status,minutes,selected,filterKey,compare])
  return <section style={{borderTop:'1px solid #334155',paddingTop:10,fontSize:12,lineHeight:1.5}}>
    <strong style={{color:'#cbd5e1'}}>TRAJECTORY FORECAST</strong>
    <div style={{display:'grid',gridTemplateColumns:'repeat(4,1fr)',gap:4,margin:'7px 0'}}>
      {[0,1,3,5,10,15,30].map(n => <button key={n} type="button" aria-pressed={minutes===n}
        onClick={()=>setMinutes(n)} style={{flex:1,padding:'5px 0',fontSize:12,
          background:n===minutes?'#0f766e':'#1e293b',color:'white',border:'1px solid #475569',borderRadius:5}}>
        {n ? n+' min' : 'Off'}</button>)}
    </div>
    {!!minutes && <>
      {minutes >= 5 && <div>
        <label><input type="checkbox" checked={compare} onChange={e=>setCompare(e.target.checked)} /> Compare experimental ML</label>
        {compare && <div style={{color:'#fbbf24'}}>Higher mean error · excluded from alerts</div>}
      </div>}
      <div style={{color:'#c4a1ff'}}>┄ ○ ML · {counts.learned}</div>
      <div style={{color:'#2dd4bf'}}>┄ ○ Constant course · {counts.moving-counts.estimated-(minutes>=5 ? 0 : counts.learned)}</div>
      <div style={{color:'#ffac42'}}>┄ ○ Signal gap · {counts.estimated}</div>
      <div style={{color:'#94a3b8',fontSize:11}}>From last AIS fix · Signal gap capped at 5 min<br/>Experimental · No automated avoidance.</div>
    </>}
  </section>
}
