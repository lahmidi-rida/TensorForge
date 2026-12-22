// Match the C++ shape order exactly, including the row-major channel layout.
function predict(input,weights){
  const [kernel,bias,wh,bh,wo,bo]=weights
  const features=Array(144).fill(0)
  for(let y=0;y<6;y++)for(let x=0;x<6;x++)for(let c=0;c<16;c++){
    let v=bias[c]
    for(let j=0;j<3;j++)for(let i=0;i<3;i++)
      v+=input[(y+j)*8+x+i]/16*kernel[(j*3+i)*16+c]
    const index=((y>>1)*3+(x>>1))*16+c
    features[index]=Math.max(features[index],v)
  }
  function dense(a,w,b){
    return b.map((v,c)=>a.reduce((s,x,i)=>s+x*w[i*b.length+c],v))
  }
  const hidden=dense(features,wh,bh).map(x=>Math.max(x,0))
  const logits=dense(hidden,wo,bo)
  const z=logits.map(x=>Math.exp(x-Math.max(...logits)))
  const sum=z.reduce((a,b)=>a+b)
  return {features,logits,scores:z.map(x=>x/sum)}
}
if(typeof module!=='undefined')module.exports=predict
