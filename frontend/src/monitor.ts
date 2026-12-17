export type XY = [number,number]
export type Zone = {name:string, points:XY[]}
export type LogRow = {key:string,t:number,id:string,source:string,message:string}
export function contains(p:XY,ring:XY[]) {
  let inside=false
  for(let i=0,j=ring.length-1;i<ring.length;j=i++){
    const [x,y]=ring[i], [a,b]=ring[j]
    if((y>p[1])!==(b>p[1]) && p[0]<(a-x)*(p[1]-y)/(b-y)+x) inside=!inside
  }
  return inside
}
export function validPolygon(p:XY[]){
  if(p.length<3 || new Set(p.map(v=>v.join(','))).size!==p.length) return false
  function side(a:XY,b:XY,c:XY){return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])}
  let area=0
  for(let i=0;i<p.length;i++){
    const a=p[i], b=p[(i+1)%p.length]
    area+=a[0]*b[1]-a[1]*b[0]
    for(let j=i+2;j<p.length;j++){
      if(!i && j===p.length-1)continue
      const c=p[j], d=p[(j+1)%p.length]
      if(side(a,b,c)*side(a,b,d)<=0 && side(c,d,a)*side(c,d,b)<=0 &&
        Math.max(Math.min(a[0],b[0]),Math.min(c[0],d[0]))<=Math.min(Math.max(a[0],b[0]),Math.max(c[0],d[0])) &&
        Math.max(Math.min(a[1],b[1]),Math.min(c[1],d[1]))<=Math.min(Math.max(a[1],b[1]),Math.max(c[1],d[1])))return false
    }
  }
  return Math.abs(area)>1e-10
}
export function read<T>(name:string,initial:T):T{
  try{return JSON.parse(localStorage.getItem(name)??'null')??initial}catch{return initial}
}
export function csv(rows:(string|number)[][]){
  const text=rows.map(r=>r.map(value=>{
    const s=String(value)
    return '"'+(/^[=+@\-\t\r]/.test(s)?"'":"")+s.replaceAll('"','""')+'"'
  }).join(',')).join('\r\n')
  const url=URL.createObjectURL(new Blob(['\uFEFF'+text],{type:'text/csv;charset=utf-8'}))
  const link=document.createElement('a')
  link.download='SeaGuard-'+Date.now()+'.csv'
  link.href=url
  link.click()
  setTimeout(()=>URL.revokeObjectURL(url),1000)
}
export const date=(t:number)=>new Date(t*1000).toISOString().slice(0,19).replace('T',' ')
