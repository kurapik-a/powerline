const fs=require('fs'),vm=require('vm'),assert=require('assert')
process.chdir(__dirname)
let read=f=>fs.readFileSync(f,'utf8')
let ctx=new Proxy({},{get:()=>()=>{}})
function elem(){return {checked:true,selectedIndex:0,style:{},dataset:{},kids:[],add(){},append(...a){this.kids.push(...a)},replaceChildren(){this.kids=[]},querySelectorAll(){return this.kids.map(k=>k.kids[1])},getContext(){return ctx}}}
let e={},env={document:{getElementById:n=>e[n]??=elem(),createElement:elem,body:{append(s){vm.runInContext(read(s.src),env)}}},Image:class{naturalWidth=640;width=640;height=640},Option:class{}}
vm.createContext(env)
vm.runInContext(read('list.js')+'\n'+read('index.html').split('<script>')[1].split('</script>')[0],env)
for(let i=1;i<=61;i++){
 for(let j=0;j<=5;j++){
   e.mode.selectedIndex=j;env.layout()
   assert.equal(e.grid.kids.length,j===5?4:j?2:8)
 }
 assert(fs.existsSync(e.sheet.href)&&fs.existsSync(e.src.href));env.go(1)
}
assert.equal(e.photo.selectedIndex,0)
console.log('61 x 6 gallery layouts OK (mock canvas)')
