import {destination, projections} from './src/forecast.ts'
import assert from 'node:assert/strict'
const v={latitude:0,longitude:0,speed:12,course:90,timestamp:100}
assert.ok(Math.abs(destination(v,300)[0]-1/60)<0.0001)
const cache=new Map([['1',v],['2',{...v,speed:0.1}]])
assert.equal(projections(cache,101,3,false,null).moving,1)
assert.equal(projections(cache,102,3,true,null).estimated,1)
assert.equal(projections(cache,160,3,false,null).estimated,1)
assert.equal(projections(cache,160,0,false,null).data.features.length,0)
assert.equal(projections(cache,400,3,true,null).moving,0)
assert.equal(cache.size,0)
console.log('PASS')
const ml={...v,forecast:Array.from({length:7},(_,i)=>[i*.001,i*i*.001])}
const paths=new Map([['1',ml]])
const result=projections(paths,100,3,false,null)
assert.equal(result.learned,1)
assert.deepEqual(result.data.features[0].geometry.coordinates[3],ml.forecast[3])
assert.equal(projections(paths,100,5,false,null).learned,0)
assert.equal(projections(paths,100,3,true,null).learned,0)
console.log('ML PASS')
const longPaths={'30':Array.from({length:11},(_,i)=>[i*.01,i*.01])}
const longCache=new Map([['1',{...v,longPaths}]])
assert.equal(projections(longCache,100,30,false,null).learned,0)
const comparison=projections(longCache,100,30,false,null,true)
assert.equal(comparison.learned,1)
assert.deepEqual(comparison.data.features[1].geometry.coordinates.at(-1),[.1,.1])
assert.equal(projections(longCache,100,30,true,null,true).learned,0)
console.log('MULTI PASS')
