import {validPolygon,contains} from './src/monitor.ts'
import assert from 'node:assert/strict'
const zone=[[1,1],[2,1],[2,2],[1,2]]
assert.ok(validPolygon(zone))
assert.ok(!validPolygon([zone[0],zone[2],zone[1],zone[3]]))
assert.ok(!validPolygon([[1,1],[1,2],[1,3]]))
assert.ok(contains([1.5,1.5],zone))
assert.ok(!contains([2.5,1.5],zone))
console.log('Zone checks passed')
