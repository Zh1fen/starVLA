const $=s=>document.querySelector(s)
const tabs=['总览','仿真场景','机器人','物体资产','任务编辑']
const labels=['StarVLA 已接入','ManiSkill 内置','展示布景','RoboTwin 模型']
const descriptions=['','StarVLA 抓放场景、ManiSkill 内置任务，以及为展厅搭建的三组静态布景。','按模型与末端配置展示。Panda 和 PiPER X 有配套抓放示例。其他本体的任务与策略支持请查看配置。','任务组件来自实际场景。生活用品与工具使用 RoboTwin 外观模型，在 ManiSkill 中单独布光渲染。']
const pathOf=key=>'images/'+key+'.webp'
const icon=(d,s=19)=>'<svg width="'+s+'" height="'+s+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+d+'"/></svg>'
const arrow=icon('M5 19 19 5M6 5h13v13')
const stack=icon('M2 8 12 3l10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',15)
const chevron=icon('m9 5 7 7-7 7',17)
const badge=d=>'<span class="source s'+d.src+'">'+labels[d.src]+'</span>'
const link=(id,text)=>'<button data-id="'+id+'">'+text+'</button>'
const panel=$('dialog'), search=$('input'), stage=$('.stage'), img=$('.stage img')
let tab=0, filter='全部', current, angle, visible=[], cycle=[]
const group=t=>catalog.filter(d=>d.t===t)
const count=t=>group(t).length
const tabBtn=(t,text)=>'<button class="more" data-tab="'+t+'">'+text+' '+chevron+'</button>'
const features=[
  ['set0_0','书桌工作站','Franka Panda · 6 个视角','data-id="'+catalog.findIndex(d=>d.views.includes('set0_0'))+'"'],
  ['groupbot1','机器人',count(2)+' 种配置','data-tab="2"'],
  ['groupobj2','物体资产',count(3)+' 组','data-tab="3"']
]
function hero(){
  return '<section class="hero">'+features.map(([key,title,sub,attr],i)=>
    '<button class="tile '+(i?'':'big')+'" '+attr+'><img src="'+pathOf(key)+'" alt="">'+
    (i?'':'<span class="flag">'+stack+' 展示布景</span>')+
    '<span class="cap"><strong>'+title+'<small>'+sub+'</small></strong><span class="round">'+arrow+'</span></span></button>'
  ).join('')+'</section>'
}
function cards(list){
  if(!list.length)return '<div class="empty">没有找到匹配的展品。<button data-tab="0">返回总览</button></div>'
  visible.push(...list)
  return '<div class="grid">'+list.map(d=>{
    const caption=d.t===1?d.bot+' · '+d.kind:d.t===2?d.kind+' · '+d.code:d.kind+' · '+d.code.split('/')[0]
    return '<button class="card" data-id="'+catalog.indexOf(d)+'"><span class="photo"><img loading="lazy" alt="" src="'+pathOf(d.views[0])+'"><span class="count">'+stack+d.views.length+'</span></span><span class="row"><strong>'+d.title+'</strong>'+badge(d)+'</span><span class="sub">'+caption+'</span></button>'
  }).join('')+'</div>'
}
function render(){
  visible=[]
  const q=search.value.trim().toLowerCase()
  $('nav').innerHTML=tabs.map((t,i)=>'<button data-tab="'+i+'" class="'+(!q&&tab===i?'active':'')+'">'+t+'</button>').join('')
  const title=q?'搜索结果':tab?tabs[tab]:'ManiSkill 仿真展厅'
  let html='<div class="row intro"><h1>'+title+'</h1><span class="meta">SAPIEN &nbsp; / &nbsp; 1800 × 1200</span></div>'
  if(tab===4&&!q){$('#content').innerHTML=html;configureScene();return}
  if(q){
    html+=cards(catalog.filter(d=>[d.title,d.code,d.bot,d.desc,d.kind,labels[d.src],tabs[d.t]].join(' ').toLowerCase().includes(q)))
  }else if(!tab){
    html+=hero()
    const picks=[
      ['PiPER X 定点放置','红方块入托盘','双臂堆叠','厨房台面','彩色桥架装配','早餐餐桌','工具台','三指旋阀'],
      ['AgileX PiPER X','Franka Panda','Fetch','Unitree G1'],
      ['魔方','手电钻','绿植','地球仪','方块与托盘','桥架与底座','L 形工具','小球与浅座']
    ]
    picks.forEach((ids,i)=>{
      html+='<div class="bar"><h2>'+tabs[i+1]+'<span>'+count(i+1)+'</span></h2>'+tabBtn(i+1,'查看全部')+'</div>'+cards(ids.map(k=>catalog.find(d=>d.title===k)).filter(Boolean))
    })
  }else{
    const all=group(tab)
    const category=d=>tab===1?labels[d.src]:d.kind
    const list=all.filter(d=>filter==='全部'||category(d)===filter)
    const options=['全部',...new Set(all.map(category))]
    html+='<p class="note">'+descriptions[tab]+'</p><div class="bar"><div class="tags">'+options.map(v=>'<button class="'+(filter===v?'active':'')+'" data-filter="'+v+'">'+v+'</button>').join('')+'</div><span class="sub">'+list.length+' 项</span></div>'+cards(list)
  }
  $('#content').innerHTML=html
}
function show(d,keep=false){
  if(!keep)cycle=visible.includes(d)?visible:group(d.t)
  current=d
  $('#source').innerHTML=badge(d)
  $('#title').textContent=d.title
  const source=['','来自 ManiSkill 自带任务。','在 ManiSkill 内摆放 RoboTwin 外观模型，部分物件调整了比例。仅用于布景，未配置抓取物理或任务判定。','外观模型来自 RoboTwin，使用统一背景单独渲染。未验证碰撞体或抓取。'][d.src]
  $('#about').innerHTML=(d.desc?'<p>'+d.desc+'</p>':'')+(source&&!(d.src===1&&d.t===2)?'<p class="sub" style="margin-top:9px">'+source+'</p>':'')
  $('#info').innerHTML='<div class="sub">'+d.kind+(d.bot?' · '+d.bot:'')+'</div><code>'+d.code+'</code>'
  const target=d.robot==='piper_x'?tableID:d.src===0?pickID:d.code
  if(registry.tasks[target]){
    const go=document.createElement('button')
    go.className='goBuild'
    go.textContent='打开任务配置 ↗'
    go.onclick=()=>{chosenTask=target;chosenRobot=d.robot||'panda_wristcam';panel.close();tab=4;search.value='';render();scrollTo(0,0)}
    $('#info').append(go)
  }
  const related=d.links.length?d.links.map(n=>catalog.find(x=>x.code.startsWith(String(n).padStart(3,'0')+'_'))):
    d.src===3?catalog.filter(x=>x.links.includes(parseInt(d.code))):catalog.filter(x=>x!==d&&x.code===d.code)
  $('.related').innerHTML=related.length?'<div class="sub">'+(d.links.length?'查看桌面物件':d.t===3?'查看所在场景':'查看任务组件')+'</div>'+related.map(x=>link(catalog.indexOf(x),x.title)).join(''):''
  $('.thumbs').innerHTML=d.views.map((k,i)=>'<button data-view="'+i+'" aria-label="视角 '+(i+1)+'"><img alt="" src="'+pathOf(k)+'"></button>').join('')
  $('.switches').style.display=cycle.length>1?'flex':'none'
  view(0)
  if(!panel.open) panel.showModal()
  panel.scrollTop=0
}
function view(index){
  angle=(index+current.views.length)%current.views.length
  img.src=pathOf(current.views[angle])
  img.alt=current.title+'，视角 '+(angle+1)
  stage.classList.remove('zoom')
  document.querySelectorAll('.thumbs button').forEach((b,i)=>b.classList.toggle('active',i===angle))
  $('#hint').textContent='视角 '+(angle+1)+' / '+current.views.length+'　← → 切换　点击图片放大'
}
function browse(dir){show(cycle[(cycle.indexOf(current)+dir+cycle.length)%cycle.length],true)}
document.addEventListener('click',e=>{
  const b=e.target.closest('button')
  if(!b)return
  const a=b.dataset
  if('tab' in a){tab=Number(a.tab);filter='全部';search.value='';render();scrollTo(0,0)}
  if('filter' in a){filter=a.filter;render()}
  if('id' in a)show(catalog[Number(a.id)])
  if('view' in a)view(Number(a.view))
})
search.oninput=()=>{render();scrollTo(0,0)}
$('.close').innerHTML=icon('M6 6l12 12M6 18 18 6')
$('.close').onclick=()=>panel.close()
$('.prev').innerHTML=icon('M15 5 8 12l7 7')
$('.next').innerHTML=chevron
$('.prev').onclick=()=>view(angle-1)
$('.next').onclick=()=>view(angle+1)
$('#back').onclick=()=>browse(-1)
$('#forward').onclick=()=>browse(1)
$('.expand').innerHTML=icon('M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6')
$('.expand').onclick=()=>{img.style.transformOrigin='center';stage.classList.toggle('zoom')}
panel.onclick=e=>{if(e.target===panel)panel.close()}
panel.onkeydown=e=>{
  if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();view(angle+(e.key==='ArrowLeft'?-1:1))}
}
function origin(e){
  const r=stage.getBoundingClientRect()
  img.style.transformOrigin=(e.clientX-r.x)+'px '+(e.clientY-r.y)+'px'
}
let down
img.onpointerdown=e=>{down=e.clientX;img.setPointerCapture(e.pointerId)}
img.onpointermove=e=>{if(stage.classList.contains('zoom'))origin(e)}
img.onpointerup=e=>{
  if(!stage.classList.contains('zoom')&&Math.abs(e.clientX-down)>48)view(angle+(e.clientX<down?1:-1))
  else if(Math.abs(e.clientX-down)<15){origin(e);stage.classList.toggle('zoom')}
}
render()
