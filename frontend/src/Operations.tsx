import {useEffect,useRef,useState} from 'react'
import {createPortal} from 'react-dom'
import type {RefObject} from 'react'
import type {Map as MapGL,GeoJSONSource,MapMouseEvent} from 'maplibre-gl'
import type {FeatureCollection} from 'geojson'
import type {ReplayData,VesselState} from './replayEngine'
import type {DetectionData} from './detectionEngine'
import type {MaritimeAlert} from './alertEngine'
import type {CollisionAlert} from './collisionEngine'
import {contains,csv,date,read,validPolygon} from './monitor'
import type {Zone,XY,LogRow} from './monitor'
import Evaluation from './Evaluation'
import './Operations.css'

type Props={chart:RefObject<MapGL|null>,ready:boolean,revision:number,mode:string,now:number,
  vessels:VesselState[],alerts:MaritimeAlert[],risks:CollisionAlert[],data:ReplayData|null,
  detection:DetectionData|null,status:string}
const tabs=['Overview','History','Zones','Explain','Evaluation','What if','Settings']
const store='sg.v2.'
const sizes=(s:number)=>s<1?0:s<5?1:s<15?2:3
const bands=['<1 kn','1–5 kn','5–15 kn','≥15 kn']
const safeWrite=(key:string,obj:unknown)=>{try{localStorage.setItem(key,JSON.stringify(obj));return true}catch{return false}}
function WhatIf(){
 const [params,set]=useState([1,1,10,90,10,180])
 const [x,y,s,h,b,k]=params,rad=Math.PI/180
 const u=b*Math.sin(k*rad)-s*Math.sin(h*rad),v=b*Math.cos(k*rad)-s*Math.cos(h*rad)
 const t=Math.max(0,Math.min(.5,-(x*u+y*v)/(u*u+v*v||1)))
 const d=Math.hypot(x+t*u,y+t*v)
 return <><h3>Two-vessel sandbox</h3><p>Illustrative straight paths over 30 min. Independent of live alerts. No maneuver recommendations.</p>
 <div className="sg-grid">{['B east of A (NM)','B north of A (NM)','A speed (kn)','A course (°)','B speed (kn)','B course (°)'].map((label,i)=><label key={label}>{label}
 <input type="number" value={params[i]} onChange={e=>set(params.map((a,j)=>j===i?Math.max(i<2?-100:0,Math.min(i===3||i===5?360:100,Number(e.target.value))):a))}/></label>)}</div>
 <h3>Minimum separation {d.toFixed(2)} NM · {Math.round(t*60)} min from start</h3></>
}
export default function Operations({chart,ready,revision,mode,now,vessels,alerts,risks,data,detection,status}:Props){
 const [tab,show]=useState('')
 const [light,setLight]=useState(()=>read(store+'light',false))
 const [query,search]=useState('')
 const [from,setFrom]=useState('')
 const [to,setTo]=useState('')
 const [zones,setZones]=useState<Zone[]>(()=>read(store+'zones',[]))
 const [draft,draw]=useState<XY[]|null>(null)
 const [name,rename]=useState('')
 const [history,setHistory]=useState<LogRow[]>(()=>read(store+mode,[]))
 const [warning,warn]=useState('')
 const [focus,pick]=useState('')
 const [notice,notify]=useState('')
 const [hours,range]=useState(0)
 const last=useRef(new Map<string,VesselState>())
 const previous=useRef(0)
 const recent=useRef(new Map<string,number>())
 const baseline=useRef<number[]>([])
 const [drift,setDrift]=useState<number|null>(null)
 const [snapshot,setSnapshot]=useState(0)
 const streaming=mode==='live'||mode==='demo'
 const tick=Math.floor(now)
 useEffect(()=>{
   if(!safeWrite(store+'zones',zones)||!safeWrite(store+mode,history))warn('Local storage unavailable. Export CSV to keep a copy.')
 },[history,zones,mode])
 useEffect(()=>{
   if(!notice)return
   const id=setTimeout(()=>notify(''),8000)
   return ()=>clearTimeout(id)
 },[notice])
 useEffect(()=>{
   if(!data||!tick)return
   const prev=previous.current
   if(tick===prev && last.current.size && !streaming && !detection)return
   if(tick<prev||tick-prev>120){last.current.clear();recent.current.clear();baseline.current=[];setDrift(null)}
   if(recent.current.size>5000)recent.current.clear()
   previous.current=tick
   const batch:LogRow[]=[]
   const add=(t:number,id:string,source:string,message:string,hold=0)=>{
     const key=[id,source,message].join('|')
     if(t-(recent.current.get(key)??0)<hold)return
     recent.current.set(key,t)
     batch.push({key:key+'|'+t,t,id,source,message})
   }
   for(const a of alerts.slice(0,500))if(a.timestamp<=tick && !recent.current.has(a.id)){add(a.timestamp,a.vesselId,a.source,a.type);recent.current.set(a.id,tick)}
   for(const a of risks)add(a.timestamp,a.pair_id,'CPA',a.risk_level+' · '+(a.method??'physical'),300)
   const counts=[0,0,0,0]
   const seen=new Set<string>()
   for(const v of vessels){
     counts[sizes(v.speed)]++
     const id=v.vessel_id
     seen.add(id)
     const p=last.current.get(id)
     if(streaming && tick-v.timestamp>=90 && tick-v.timestamp<=120)
       add(tick,id,'AIS','Delayed position ≥90 s',300)
     if(p && p.trip_id===v.trip_id && v.timestamp>p.timestamp && v.timestamp-p.timestamp<=120){
       for(const z of zones){
         const was=contains([p.longitude,p.latitude],z.points)
         const inside=contains([v.longitude,v.latitude],z.points)
         if(was!==inside){
           const msg=(inside?'Entered ':'Exited ')+z.name
           add(v.timestamp,id,'Zone',msg)
           notify(id+' · '+msg)
         }
       }
     }
     last.current.set(id,v)
   }
   for(const [id,v] of last.current){
     if(!seen.has(id)&&tick-v.timestamp>120){
       if(streaming)add(tick,id,'AIS','No position for 120 s',300)
       last.current.delete(id)
     }
   }
   if(vessels.length>=5){
     const fractions=counts.map(c=>c/vessels.length)
     if(!baseline.current.length)baseline.current=fractions
     setDrift(50*fractions.reduce((s,p,i)=>s+Math.abs(p-baseline.current[i]),0))
   }else setDrift(null)
   if(batch.length)setHistory(old=>Array.from(new Map([...old,...batch].map(r=>[r.key,r])).values()).sort((a,b)=>b.t-a.t).slice(0,1500))
   if(streaming)setSnapshot(Date.now())
 },[tick,vessels,alerts,risks,zones,data,streaming])
 useEffect(()=>{
   const map=chart.current
   if(!map||!ready)return
   const geo:FeatureCollection={type:'FeatureCollection',features:zones.map(z=>({type:'Feature',properties:{name:z.name},geometry:{type:'Polygon',coordinates:[[...z.points,z.points[0]]]}}))}
   if(draft?.length){
     for(const pt of draft)geo.features.push({type:'Feature',properties:{},geometry:{type:'Point',coordinates:pt}})
     if(draft.length>1)geo.features.push({type:'Feature',properties:{},geometry:{type:'LineString',coordinates:draft}})
   }
   const src=map.getSource<GeoJSONSource>('sg-zones')
   if(src)src.setData(geo)
   else{
     map.addSource('sg-zones',{type:'geojson',data:geo})
     map.addLayer({id:'sg-region',type:'fill',source:'sg-zones',filter:['==',['geometry-type'],'Polygon'],paint:{'fill-color':'#fbbf24','fill-opacity':.15}})
     map.addLayer({id:'sg-border',type:'line',source:'sg-zones',paint:{'line-color':'#fbbf24','line-width':2}})
     map.addLayer({id:'sg-vertices',type:'circle',source:'sg-zones',filter:['==',['geometry-type'],'Point'],paint:{'circle-color':'#fbbf24','circle-radius':5}})
   }
   if(!draft)return
   const click=(e:MapMouseEvent)=>draw(old=>old&&old.length<80?[...old,[e.lngLat.lng,e.lngLat.lat] as XY]:old)
   map.getCanvas().style.cursor='crosshair'
   map.on('click',click)
   return ()=>{map.off('click',click);map.getCanvas().style.cursor=''}
 },[chart,ready,revision,draft,zones])
 useEffect(()=>{
   const close=(e:KeyboardEvent)=>{if(e.key==='Escape'){show('');draw(null)}}
   window.addEventListener('keydown',close)
   return ()=>window.removeEventListener('keydown',close)
 },[])
 const filtered=history.filter(r=>(!from||date(r.t).slice(0,10)>=from)&&(!to||date(r.t).slice(0,10)<=to)&&(!hours||r.t>=now-hours*3600)&&r.t<=now&&[r.id,r.message,r.source].join(' ').toLowerCase().includes(query.toLowerCase()))
 const groups=new Map<string,number[]>()
 const types=new Map(data?.trajectories.map(t=>[t.vessel_id,(t as {vessel_type?:string}).vessel_type??'Unknown']))
 const counts=[0,0,0,0]
 for(const v of vessels){
   counts[sizes(v.speed)]++
   const type=types.get(v.vessel_id)??'Unknown'
   if(!groups.has(type))groups.set(type,[])
   groups.get(type)!.push(v.speed)
 }
 const windows=(detection?.ai_windows??[]).filter(w=>w.available_at<=tick).sort((a,b)=>b.available_at-a.available_at)
 const selected=windows.find(w=>w.vessel_id===(focus||windows[0]?.vessel_id))
 const byHour=new Map<string,number>()
 for(const r of filtered){const h=date(r.t).slice(0,13);byHour.set(h,(byHour.get(h)??0)+1)}
 const ui=<div className={'ops '+(light?'ops-light':'')}>
 {notice&&!tab&&<button className="ops-toast" onClick={()=>show('History')}>{notice}</button>}
 {draft&&<div className="ops-draw"><b>{name}</b> · Click the map to add vertices ({draft.length}/80)
 <button onClick={()=>draw(draft.slice(0,-1))}>Undo</button><button disabled={!validPolygon(draft)} onClick={()=>{setZones([...zones,{name,points:draft}]);draw(null);rename('');show('Zones')}}>Save zone</button><button onClick={()=>draw(null)}>Cancel</button></div>}
 {tab&&<div className="ops-shade" onClick={()=>show('')}><section className="ops-dialog" role="dialog" aria-label="SeaGuard operations" onClick={e=>e.stopPropagation()}>
 <header className="sg-row"><div><small>SEAGUARD / {mode.toUpperCase()}</small><h2>{tab}</h2></div>
 <div><button onClick={()=>window.print()}>Print / PDF</button><button onClick={()=>show('')}>Close ×</button></div></header>
 <nav>{tabs.map(t=><button key={t} aria-pressed={t===tab} onClick={()=>show(t)}>{t}</button>)}</nav>
 {warning&&<p>{warning}</p>}
 {tab==='Overview'&&<>
 <p>{tick?date(tick)+' UTC':'Waiting for data'} · {streaming?status:'Replay'} {streaming&&snapshot>0&&data?' · last frame '+new Date(snapshot).toISOString().slice(11,19)+' UTC':''}</p>
 <div className="sg-kpis">{[['Active vessels',vessels.length],['Moving ≥ 1 kn',vessels.length-counts[0]],['Collision pairs',risks.length],['Saved events',history.length]].map(([k,v])=><div key={k}>{k}<strong>{v}</strong></div>)}</div>
 <div className="sg-grid"><article><h3>Speed distribution</h3>{counts.map((n,i)=><div className="sg-line" key={i}>{bands[i]}<i style={{width:100*n/(vessels.length||1)+'%'}}/>{n}</div>)}
 <p>Distribution shift vs first frame with ≥5 vessels · {drift==null?'—':drift.toFixed(1)+'%'}</p></article>
 <article><h3>Fleet by type</h3><table><thead><tr><th>Type</th><th>Count</th><th>Mean kn</th></tr></thead><tbody>{[...groups].map(([k,v])=><tr key={k}><td>{k}</td><td>{v.length}</td><td>{(v.reduce((a,b)=>a+b,0)/v.length).toFixed(1)}</td></tr>)}</tbody></table></article></div>
 <div className="sg-row"><h3>Events by UTC hour</h3><button onClick={()=>csv([['Vessel','UTC','Latitude','Longitude','Speed kn','Course'],...vessels.map(v=>[v.vessel_id,date(v.timestamp),v.latitude,v.longitude,v.speed,v.course])])}>Export vessels</button></div>
 {[...byHour].slice(0,12).map(([h,n])=><div className="sg-line hours" key={h}>{h}h<i style={{width:100*n/Math.max(...byHour.values())+'%'}}/>{n}</div>)}
 {!byHour.size&&<p>No saved events in the history filter.</p>}
 <p>Browser history for this source · latest 1,500 events. Experimental estimates only.</p>
 </>}
 {tab==='History'&&<>
 <div className="sg-row"><input placeholder="Vessel, source or event" value={query} onChange={e=>search(e.target.value)}/><select value={hours} onChange={e=>range(Number(e.target.value))}><option value={0}>All times</option><option value={1}>Last hour</option><option value={24}>Last 24 hours</option></select>
 <input type="date" aria-label="From" value={from} onChange={e=>setFrom(e.target.value)}/><input type="date" aria-label="To" value={to} onChange={e=>setTo(e.target.value)}/>
 <button onClick={()=>csv([['UTC','Vessel','Source','Event'],...filtered.map(r=>[date(r.t),r.id,r.source,r.message])])}>CSV · {filtered.length}</button></div>
 <p>Recorded while this page was open · same collision pair and severity grouped for five minutes.</p>
 <table><thead><tr><th>UTC</th><th>Vessel / pair</th><th>Source</th><th>Event</th></tr></thead><tbody>{filtered.map(r=><tr key={r.key}><td>{date(r.t)}</td><td>{r.id}</td><td>{r.source}</td><td>{r.message}</td></tr>)}</tbody></table>
 {!filtered.length&&<p>No matching events.</p>}</>}
 {tab==='Zones'&&<><h3>Draw a monitoring zone</h3><p>Enter a name, click Draw, then select three or more corners on the map. Avoid intersecting edges. Entry and exit events appear in History. Zones stay in this browser.</p>
 <input value={name} maxLength={50} placeholder="Zone name" onChange={e=>rename(e.target.value)}/>
 <button disabled={!ready||!name.trim()||zones.some(z=>z.name===name.trim())} onClick={()=>{rename(name.trim());draw([]);show('')}}>Draw on map</button>
 {zones.map(z=><div className="sg-row" key={z.name}><h3>{z.name} · {vessels.filter(v=>contains([v.longitude,v.latitude],z.points)).length} inside</h3><div>
 <button onClick={()=>{chart.current?.flyTo({center:z.points[0],zoom:12});show('')}}>Locate</button>
 <button onClick={()=>{if(confirm('Remove this zone?'))setZones(zones.filter(x=>x!==z))}}>Remove</button></div></div>)}</>}
 {tab==='Explain'&&<><h3>Transformer · feature errors</h3>
 <p>Latest available window per vessel. Higher scores indicate larger calibrated reconstruction errors. These are diagnostic signals, not causal explanations.</p>
 <select value={focus} onChange={e=>pick(e.target.value)}><option value="">Most recent vessel</option>{[...new Set(windows.map(w=>w.vessel_id))].map(id=><option key={id}>{id}</option>)}</select>
 {selected?<><h3>{selected.vessel_id} · {selected.regime} · score {selected.ai_score.toFixed(2)}</h3>
 <p>{date(selected.end_timestamp)} UTC · {selected.ai_anomaly?'Flagged':'Below alert threshold'}</p>
 {Object.entries(selected.feature_scores).sort((a,b)=>b[1]-a[1]).map(([k,n])=><div className="sg-line hours" key={k}>{k}<i style={{width:100*n/Math.max(1,...Object.values(selected.feature_scores))+'%',background:n>1?'#fb916c':'#2dd4bf'}}/>{n.toFixed(2)}</div>)}</>:<p>No completed window. The model needs 30 minutes of eligible data.</p>}</>}
 {tab==='Evaluation'&&<Evaluation/>}
 {tab==='What if'&&<WhatIf/>}
 {tab==='Settings'&&<><h3>Workspace</h3><label><input type="checkbox" checked={light} onChange={e=>{setLight(e.target.checked);safeWrite(store+'light',e.target.checked)}}/> Light report theme</label>
 <p>Event log and custom zones are local to this browser and origin. Live and replay history are separated. No credentials are stored here.</p>
 <button onClick={()=>{if(confirm('Clear events for this source?'))setHistory([])}}>Clear {mode} history</button></>}
 </section></div>}
 </div>
 return <><button className="ops-open" onClick={()=>show('Overview')}>Analytics &amp; reports ↗</button>{createPortal(ui,document.body)}</>
}
