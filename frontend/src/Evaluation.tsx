import shap from './results/explain.json'
import broad from './results/collision1.json'
import motion from './results/motion.json'
import anomaly from './results/anomaly.json'
import collision from './results/collision.json'
import horizons from './results/horizons.json'
import {csv} from './monitor'

function curve(points:number[][],text:string){
  return <figure><figcaption>{text}</figcaption><svg viewBox="0 0 205 106" role="img" aria-label={text}>
    <path d="M2 2 V102 H202" stroke="#7893ae" fill="none"/>
    <polyline fill="none" stroke="#2dd4bf" strokeWidth="2" points={points.map(([x,y])=>[2+200*x,102-100*y].join(',')).join(' ')}/>
  </svg></figure>
}
type Result=typeof anomaly.Physical
function Scores({results}:{results:Record<string,Result>}){
  return <table><thead><tr>{['Detector','N','Accuracy','Precision','Recall','F1','TN / FP / FN / TP'].map(h=><th key={h}>{h}</th>)}</tr></thead>
  <tbody>{Object.entries(results).map(([name,r])=><tr key={name}><td>{name}</td><td>{r.n}</td>
    {[r.accuracy,r.precision,r.recall,r.f1].map((v,i)=><td key={i}>{(100*v).toFixed(1)}%</td>)}<td>{r.matrix.flat().join(' / ')}</td></tr>)}</tbody></table>
}
export default function Evaluation(){
 const a=anomaly.Transformer
 const models=[...motion.metrics].sort((a,b)=>a.fde-b.fde)
 const heading=['3 min','ADE m','FDE m','MAE m','RMSE m','P90 m','ms / sample']
 return <>
  <div className="sg-row"><h3>Trajectory error · 3 minutes</h3><button onClick={()=>csv([heading,...models.map(r=>[r.model,r.ade,r.fde,r.mae,r.rmse,r.p90,r.ms])])}>CSV</button></div>
  <p>NaviSight · {motion.train.toLocaleString()} train windows on {motion.ships[0]} vessels and {motion.test.toLocaleString()} test windows on {motion.ships[1]} other vessels. Overlapping windows. Lower error is better.</p>
  <table><thead><tr>{heading.map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{models.map(r=><tr key={r.model}><td>{r.model}</td>
    {[r.ade,r.fde,r.mae,r.rmse,r.p90].map((n,i)=><td key={i}>{n.toFixed(1)}</td>)}<td>{r.model==='Constant'?'—':r.ms.toFixed(4)}</td></tr>)}</tbody></table>
  <p>ADE averages displacement across six steps. FDE and P90 use the endpoint. MAE and RMSE use both coordinate axes. Batch timings exclude feature preparation. Research models only.</p>
  <h3>Why ExtraTrees adjusts the forecast</h3>
  <p>Approximate SHAP · mean absolute contribution to forward displacement at 3 min, in metres. 256 held-out examples, 32 random permutations each. These rankings explain the benchmark model, not an individual live decision.</p>
  {shap.features.map(([label,value])=><div className="sg-line hours" key={label}>{label}<i style={{width:100*Number(value)/Number(shap.features[0][1])+'%'}}/>{Number(value).toFixed(1)} m</div>)}
  <p>Separate calibration experiment · 90th percentile radius {shap.q90.toFixed(0)} m on {shap.calibration} windows. Test coverage {(100*shap.coverage).toFixed(1)}% falls short of 90%. Excluded from live alerts.</p>
  <h3>Longer forecasts · five grouped folds</h3>
  {Object.entries(horizons).map(([m,v])=><div className="sg-line" key={m}><b>{m} min</b><div><i style={{width:v.constant[0]/50+'%'}}/><i style={{width:v.ml[0]/50+'%',background:'#b8a1ff'}}/></div><span>{v.constant[0]} / {v.ml[0]} m</span></div>)}
  <p>Teal = constant course. Violet = ExtraTrees. Long-range ML is excluded from alerts.</p>
  <h3>Anomalies · synthetic trials</h3><Scores results={anomaly}/>
  <p>Three seeded scenarios · a window is positive if it contains an injected event. The physical rules match the injected patterns closely. The reconstruction Transformer is separate from the trajectory model.</p>
  <div className="sg-grid">{curve(a.rocCurve,'ROC · AUC '+a.roc.toFixed(3)+' · false positive rate vs recall')}{curve(a.prCurve,'PR · area '+a.pr.toFixed(3)+' · recall vs precision')}</div>
  <h3>Close approaches · synthetic trials</h3><Scores results={{CPA:collision.CPA,Combined:collision.Combined}}/>
  <p>At the first observation, broad alerts (up to 1 NM) are compared with entry within 0.5 NM over 30 minutes. Different radii contribute to false positives. Median lead {collision.medianLeadSeconds} s on {collision.alertsWithLead} detected entries, including rechecks during the first 3 minutes. No evidence of actual collisions prevented.</p>
  <h3>Same test · reference radius 1 NM</h3>
  <Scores results={{CPA:broad.CPA,Combined:broad.Combined}}/>
  <p>Pairs initially inside 1 NM excluded. Scenario set: {broad.CPA.n} pairs. Combined includes the 3-minute ML predictor. Lead time is not maneuver time.</p>
 </>
}

