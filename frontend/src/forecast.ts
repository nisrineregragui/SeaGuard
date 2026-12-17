import type { VesselState } from './replayEngine'
import type { FeatureCollection, LineString, Point } from 'geojson'

export function destination(v: VesselState, seconds: number): [number, number] {
  const rad = Math.PI / 180
  const lat = v.latitude * rad
  const bearing = v.course * rad
  const arc = v.speed * seconds / (3600 * 3440.065)
  const y = Math.asin(Math.sin(lat)*Math.cos(arc) +
    Math.cos(lat)*Math.sin(arc)*Math.cos(bearing))
  const dx = Math.atan2(Math.sin(bearing)*Math.sin(arc)*Math.cos(lat),
    Math.cos(arc)-Math.sin(lat)*Math.sin(y))
  return [(v.longitude + dx/rad + 540)%360 - 180, y/rad]
}

export function projections(cache: Map<string,VesselState>, now: number,
  horizon: number, disconnected: boolean, selected: string | null, compare = false) {
  const data: FeatureCollection<LineString | Point> = { type:'FeatureCollection', features:[] }
  let estimated = 0
  let moving = 0
  let learned = 0
  for (const [id,v] of cache) {
    const age = Math.max(0, now - v.timestamp)
    if (age >= 300 || v.timestamp > now+5) {
      cache.delete(id)
      continue
    }
    if (!horizon || !(v.speed >= 1 && v.speed < 102.3 && v.course >= 0 && v.course < 360)) continue
    const stale = disconnected || age >= 60
    if (stale) estimated++
    moving++
    const long = compare && horizon >= 5 ? v.longPaths?.[String(horizon)] : undefined
    const path = !stale && age <= 30
      ? horizon <= 3 && v.forecast?.length === 7 ? v.forecast
        : long?.length === 11 ? long : undefined
      : undefined
    const step = horizon >= 5 ? horizon * 6 : 30
    if (path) learned++
    const at = (t:number): [number,number] => {
      if (!path) return destination(v,t)
      const i = Math.min(path.length-2,Math.floor(t/step))
      const f = t/step-i
      return [path[i][0]*(1-f)+path[i+1][0]*f,path[i][1]*(1-f)+path[i+1][1]*f]
    }
    const properties = { id, color: stale ? '#ffac42' : path ? '#c4a1ff' : '#2dd4bf', width: selected===id ? 4 : 2 }
    const end = Math.min(stale ? 300 : Math.max(180,horizon*60), age+horizon*60)
    if (path && horizon >= 5) {
      data.features.push({type:'Feature',properties:{id,color:'#2dd4bf',width:2},
        geometry:{type:'LineString',coordinates:[[v.longitude,v.latitude],destination(v,end)]}})
    }
    data.features.push({type:'Feature', properties, geometry:{type:'LineString',
      coordinates:path ? path.slice(0,Math.ceil(end/step)).concat([at(end)]) : [[v.longitude,v.latitude],at(age),at(end)]}})
    for (const [kind,t] of [['tip',end],['estimate',age]] as const) {
      data.features.push({type:'Feature', properties:{...properties,kind},
        geometry:{type:'Point',coordinates:at(t)}})
    }
  }
  return {data, estimated, moving, learned}
}
