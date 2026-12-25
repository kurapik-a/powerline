const {chromium}=require('playwright')
const assert=require('node:assert/strict')
async function test(){
 const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true})
 try{
  const p=await browser.newPage({viewport:{width:1366,height:768}})
  const errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  await p.route('**/*',route=>{
   const r=route.request()
   if(r.method()!=='GET'||!r.url().startsWith('http://127.0.0.1:3186/')){
    errors.push(r.method());return route.abort()
   }
   return route.continue()
  })
  p.setDefaultTimeout(6000)
  await p.goto('http://127.0.0.1:3186/#train-726')
  for(const id of ['726','snow_78']){
   await p.waitForFunction(id=>ready&&!busy&&cur.id.startsWith(id+'_')&&valItem?.id===cur.id,id)
   assert(await p.evaluate(()=>phase==='fine'&&cur.split==='train'&&!showPred&&!sourceView))
   assert.equal(await p.locator('#valItems button').count(),2)
   const n=await p.locator('#valShort option').count()-1
   assert.equal(n,await p.evaluate(()=>currentLines.reduce((s,l)=>s+2*l.parts.length,0)))
   console.log(id,n,await p.innerText('#decision'),await p.innerText('#labelState'))
   for(let j=0;j<n;j++){
    await p.selectOption('#valShort',String(j))
    assert(await p.evaluate(()=>selected&&scale>0&&Number.isFinite(cx)&&Number.isFinite(cy)&&!autoFit))
   }
   await p.click('#valFit')
   await p.click('#edit')
   assert(await p.isDisabled('#next'))
   await p.click('#cancelEdit')
   await p.keyboard.press('ArrowRight')
  }
  assert(await p.evaluate(()=>cur.id==='snow_78_2_1'&&!busy))
  await p.click('#prev')
  await p.waitForFunction(()=>!busy&&cur.id.startsWith('726_'))
  await p.goto('http://127.0.0.1:3186/#val-1854')
  for(const id of ['1854','148','1716','1722']){
   await p.waitForFunction(id=>ready&&!busy&&cur.id.startsWith(id+'_')&&valItem?.id===cur.id,id)
   assert.equal(await p.evaluate(()=>phase==='fine'&&cur.split==='val'&&!!edits[cur.key]&&!showPred&&!sourceView),true)
   assert.equal(await p.locator('#valItems button').count(),4)
   const n=await p.locator('#valShort option').count()-1
   console.log(id,n,await p.innerText('#decision'))
   if(id==='1854')await p.screenshot({path:'work/review_val_four_qa.png'})
   for(let j=0;j<n;j++){
    await p.selectOption('#valShort',String(j))
    assert(await p.evaluate(()=>selected&&scale>0&&Number.isFinite(cx)&&Number.isFinite(cy)&&!autoFit))
   }
   await p.click('#valFit')
   await p.click('#edit')
   assert(await p.isDisabled('#next'))
   assert(await p.evaluate(()=>document.getElementById('valBar').inert))
   await p.click('#cancelEdit')
   await p.keyboard.press('ArrowRight')
  }
  assert(await p.evaluate(()=>cur.id.startsWith('1722_')&&!busy))
  await p.click('#valItems button:first-child')
  await p.waitForFunction(()=>!busy&&cur.id.startsWith('1854_'))
  await p.click('#valLeave')
  await p.waitForFunction(()=>ready&&!busy&&!valItem)
  assert(await p.isVisible('#search'))
  assert.deepEqual(errors,[])
  console.log('OK, read-only')
 }finally{await browser.close()}
}
test().catch(e=>{console.error(e);process.exitCode=1})
