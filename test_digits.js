const assert=require('node:assert/strict')
const fs=require('node:fs')
const predict=require('./inference')
const data=require('./evaluation.json')
const weights=fs.readFileSync('cnn.weights','utf8').trim().split(/\r?\n/).map(row=>row.trim().split(/\s+/).map(Number))
let worst=0
for(const s of data.examples){
  const {logits,scores}=predict(s.pixels,weights)
  assert.equal(logits.indexOf(Math.max(...logits)),s.p)
  assert(Math.abs(scores.reduce((x,y)=>x+y)-1)<1e-12)
  logits.forEach((x,i)=>worst=Math.max(worst,Math.abs(x-s.logits[i])))
}
assert(worst<1e-9)
assert.equal(data.examples.length,data.matrix.flat().filter(Boolean).length)
assert.equal(data.correct,data.matrix.reduce((n,r,i)=>n+r[i],0))
console.log(data.examples.length,'matrix cells validated. Maximum logit error',worst)
const source=fs.readFileSync('DigitLab.html','utf8').split('<script>')[1].split('</script>')[0]
const mock=()=>({style:{},setAttribute(){},scrollIntoView(){},getContext:()=>({clearRect(){},fillRect(){}}),querySelectorAll:()=>[]})
const nodes={},tabs=[mock(),mock(),mock()],panels=[mock(),mock(),mock()]
const document={getElementById:id=>nodes[id]??=mock(),createElement:mock,
 querySelectorAll:s=>s==='nav button'?tabs:s==='section'?panels:[]}
new Function('document',source)(document)
assert.equal(nodes.digit.textContent,8)
tabs[1].onclick()
assert(!panels[1].hidden)
const miss=data.examples.find(s=>s.y!==s.p)
nodes.matrix.onclick({target:{dataset:{id:String(miss.y*10+miss.p)}}})
nodes.open.onclick()
assert.equal(nodes.digit.textContent,miss.p)
assert(nodes.truth.textContent.includes('Misclassified'))
nodes.clear.onclick()
assert.equal(nodes.score.textContent,'Draw 0–9')
nodes.mistake.onclick()
assert(nodes.truth.textContent.includes('Misclassified'))
console.log('Bundled lab navigation and sample predictions passed with DOM stubs')
