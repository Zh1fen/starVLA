// 从 ManiSkill 注册表生成配置。这里编辑世界坐标，物理效果以仿真器运行结果为准。
const tableID='StarVLA-Tabletop-v1',pickID='StarVLA-PickPlace-v1'
let chosenTask=tableID, chosenRobot='panda_wristcam'
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const option=(k,v=k)=>'<option value="'+esc(k)+'">'+esc(v)+'</option>'

function configureScene(){
 const taskIds=Object.keys(registry.tasks)
 const meshes=registry.meshes||[]
 const counts=[meshes.length+' 对网格',taskIds.length+' 个任务',Object.keys(registry.robots).length+' 种机器人配置',registry.scenes.length+' 个场景构建器']
 const list=[tableID,pickID,'PushCube-v1',...taskIds.filter(k=>![tableID,pickID,'PushCube-v1'].includes(k))]
 const names={[tableID]:'桌面任务 · 自定义',[pickID]:'Panda · 红方块入托盘','PushCube-v1':'Panda · 推块'}
 $('#content').innerHTML+='<div id="metrics">'+counts.map(x=>'<span>'+x+'</span>').join('')+'</div>'+
 '<div class="workbench"><section><div class="title">选择仿真环境</div>'+
 '<label>任务<select id="taskID">'+list.map(k=>option(k,names[k]||k)).join('')+'</select></label>'+
 '<label id="builderLabel" hidden>场景构建器<select id="builder">'+registry.scenes.map(s=>option(s)).join('')+'</select></label>'+
 '<label>机器人<select id="robotID"></select></label>'+
 '<label>执行方式<select id="runMode"><option value="step">逐步执行</option><option value="realtime_sync">实时同步</option><option value="realtime_async">实时异步</option></select></label>'+
 '<div id="tableInputs"><label>任务判定<select id="objective"><option value="place">放置 · 到达目标并松爪</option><option value="lift">抬升 · 抓住并抬高</option><option value="push">推动 · 全程限制抬高</option></select></label>'+
 '<label>物体<select id="item"><option value="box">方块</option><option value="sphere">球体</option><option value="mesh">自定义网格</option></select></label>'+
 '<div id="meshInputs" hidden><label>网格索引<select id="meshIndex">'+option(-1,'手动填写路径')+meshes.map((m,i)=>option(i,m.root.split('/').pop()+' / '+m.visual.split('/').pop())).join('')+'</select></label><p class="sub">索引只关联路径。当前初值适配魔方 base0，换模型后请核对缩放、上轴、碰撞与中心偏移。</p><label>模型目录（仿真机路径）<input id="modelRoot" value="../RoboTwin/assets/objects/073_rubikscube"></label>'+
 '<label>外观网格<input id="visual" value="visual/base0.glb"></label><label>凸碰撞网格<input id="collision" value="collision/base0.glb"></label>'+
 '<div class="row"><label>缩放<input type="number" min=".0001" step="any" id="scale" value=".04"></label><label>局部 Z 偏移 (m)<input type="number" step="any" id="offset" value="-.033"></label></div>'+
 '<label>模型向上轴<select id="up"><option>Y</option><option>Z</option></select></label></div>'+
 '<div class="row"><label><span id="sizeTitle">边长 (cm)</span><input id="edge" type="number" step=".1" min="1" max="14" value="4"></label>'+
 '<label>摩擦系数<input id="friction" type="number" min="0" max="3" step=".05" value=".7"></label></div>'+
 '<label>初始位置随机范围 ±<output id="radius">2.5</output> cm<input type="range" id="jitter" min="0" max="8" step=".1" value="2.5"></label>'+
 '<div class="row"><label>物体 X (cm)<input id="sx" type="number" min="-68" max="32" step=".5" value="0"></label><label>物体 Y (cm)<input id="sy" type="number" min="-34" max="34" step=".5" value="-8"></label></div>'+
 '<div id="destination" class="row"><label>目标 X (cm)<input id="gx" type="number" min="-68" max="32" step=".5" value="0"></label><label>目标 Y (cm)<input id="gy" type="number" min="-34" max="34" step=".5" value="14"></label></div>'+
 '<label id="heightInput" hidden>抬升目标高度 (cm)<input type="number" id="lift" value="12" min="3" max="30" step="1"></label></div>'+
 '<p class="sub" id="sourceText"></p><details><summary>注册表详情</summary><p id="details" class="sub"></p></details></section>'+
 '<section><div class="row"><div class="title" id="boardTitle">桌面俯视图</div><button class="secondary" id="resetDesk">重置</button></div>'+
 '<div id="board"><svg id="desk" viewBox="0 0 680 440"><defs><pattern id="meshGrid" width="55" height="55" x="440" y="220" patternUnits="userSpaceOnUse"><path d="M55 0H0V55" fill="none" stroke="#8fadc5" opacity=".39"/></pattern></defs>'+
 '<rect width="680" height="440" fill="url(#meshGrid)"/><g stroke="#6592ac" opacity=".85"><path d="M0 220H680 M440 0V440"/></g>'+
 '<g fill="#c8d9e7" font-size="14"><text x="17" y="26">世界坐标 · 每格 10 cm</text><text x="646" y="210">+X</text><text x="450" y="22">+Y</text><text x="15" y="418">拖动蓝色物体和红色目标</text></g>'+
 '<g id="baseArm"><circle cx="102" cy="220" r="44" fill="#506a80" stroke="#89a5ba"/><circle cx="102" cy="220" r="26" fill="#e9eff4"/><text x="102" y="288" fill="#dae8f2" font-size="14" text-anchor="middle">Panda 基座</text></g>'+
 '<g id="targetSpot" data-drag="g"><circle r="30.25" fill="#ff817f"/><circle r="22" fill="white"/><circle r="14" fill="#ff615c"/><circle r="6" fill="white"/></g>'+
 '<g id="startSpot" data-drag="s"><rect id="spread" fill="#61caf8" fill-opacity=".15" stroke="#76d9ff" stroke-dasharray="5 3"/><rect id="piece" fill="#449cff" stroke="#c9f2ff" stroke-width="2"/></g></svg>'+
 '<p class="sub">坐标示意图。虚线标出随机范围，网格物体按占位尺寸显示。实际可达性和碰撞需在仿真器检查。</p></div>'+
 '<img id="taskPhoto" hidden alt="场景参考图"><p id="notice"></p><div class="bar"><h3>运行配置</h3><button id="saveYaml">下载 YAML ↓</button></div>'+
 '<pre id="yaml"></pre><p class="sub">将文件放到 StarVLA 根目录，在配置好 Vulkan 的仿真机上执行</p><pre>python -m examples.simBenchmarks.ManiSkill.run --config scene.yaml</pre></section></div>'
 $('#taskID').value=chosenTask
 const selectedMesh=meshes.findIndex(m=>m.root.endsWith('/073_rubikscube')&&m.visual==='visual/base0.glb')
 $('#meshIndex').value=String(selectedMesh)
 const val=id=>$('#'+id).value
 const num=id=>Number(val(id))
 const meter=id=>Number((num(id)/100).toFixed(5))
 const presetFor=robot=>registry.tasks[tableID]?.presets?.[robot]||{}
 function applyLayout(robot){
   const {jitter=.025,spawn=[0,-.08],goal=[0,.14]}=presetFor(robot)
   for(const [id,v] of Object.entries({jitter,sx:spawn[0],sy:spawn[1],gx:goal[0],gy:goal[1]}))
     $('#'+id).value=Number((v*100).toFixed(4))
 }
 function options(){
  const spec=registry.tasks[chosenTask]
  const options=spec.robots||[]
  $('#robotID').innerHTML=(options.length?options.map(r=>option(JSON.stringify(r),Array.isArray(r)?r.join(' + '):r)).join(''):option('null','任务默认配置'))
  if(chosenTask===tableID){
    $('#robotID').value=JSON.stringify(chosenRobot)
    applyLayout(chosenRobot)
  }
  $('#tableInputs').hidden=$('#board').hidden=chosenTask!==tableID
  $('#builderLabel').hidden=chosenTask!=='SceneManipulation-v1'
  const photo=chosenTask!==tableID&&catalog.find(d=>d.t===1&&d.code===chosenTask)
  $('#taskPhoto').hidden=!photo
  if(photo)$('#taskPhoto').src=pathOf(photo.views[0])
  $('#boardTitle').textContent=chosenTask===tableID?'桌面俯视图':chosenTask
  $('#details').textContent='任务模块 '+spec.module+'。场景构建器 '+registry.scenes.join('、')+'。机器人配置 '+Object.keys(registry.robots).join('、')
  update()
 }
 function update(){
  const id=chosenTask, robot=JSON.parse(val('robotID')), table=id===tableID, shape=val('item'), objective=val('objective')
  const mode=val('runMode'), spec=registry.tasks[id]
  const cfg={env_id:id,mode,policy:'hold'}
  if(registry.modules.length)cfg.modules=registry.modules
  if(robot)cfg.robot=robot
  if(id==='SceneManipulation-v1')cfg.env_kwargs={scene_builder_cls:val('builder')}
  if(id===pickID||id==='PushCube-v1'&&robot==='panda'){
    Object.assign(cfg,{control:'pd_ee_delta_pose',physics_hz:500,control_hz:50,camera_hz:20})
    if(id===pickID)cfg.policy='pick'
    if(id==='PushCube-v1')Object.assign(cfg,{policy:'push',steps:140,stop_on_done:false,instruction:'Push the cube into the target circle.'})
  }
  let warning=''
  if(table){
    const lift=objective==='lift', mesh=shape==='mesh', h=meter('edge')/2
    $('#heightInput').hidden=!lift
    $('#destination').hidden=lift
    $('#targetSpot').style.display=lift?'none':''
    const preset=presetFor(robot), cube=preset.cube
    if(preset.control) Object.assign(cfg,{control:preset.control,physics_hz:500,control_hz:50,camera_hz:20})
    $('#baseArm').style.display=preset.base?'':'none'
    if(preset.base){
      const [x,y]=preset.base
      $('#baseArm').setAttribute('transform','translate('+(338+x*550)+' '+y*550+')')
      $('#baseArm text').textContent=(preset.label||robot)+' 基座'
    }
    $('#meshInputs').hidden=!mesh
    $('#sizeTitle').textContent=mesh?'占位高度 (cm)':shape==='box'?'边长 (cm)':'直径 (cm)'
    $('#radius').textContent=val('jitter')
    for(let [sel,k] of [['#startSpot','s'],['#targetSpot','g']]){
      $(sel).setAttribute('transform','translate('+(440+5.5*num(k+'x'))+' '+(220-5.5*num(k+'y'))+')')
    }
    for(let [sel,r] of [['#spread',meter('jitter')*550],['#piece',h*550]]){
      for(let k of ['x','y','width','height'])$(sel).setAttribute(k,k.length===1?-r:2*r)
    }
    $('#piece').setAttribute('rx',shape==='sphere'?h*550:2)
    const item={shape,friction:num('friction'),density:600}
    if(mesh)Object.assign(item,{root:val('modelRoot'),visual:val('visual'),collision:val('collision'),scale:num('scale'),
       offset:[0,0,num('offset')],rotation:val('up')==='Y'?[.70710678,.70710678,0,0]:[1,0,0,0]})
    else if(shape==='sphere')item.radius=h
    else item.half_size=[h,h,h]
    cfg.env_kwargs={objective,spawn:[meter('sx'),meter('sy'),h],jitter:[meter('jitter'),meter('jitter')],
      goal:lift?[meter('sx'),meter('sy'),meter('lift')]:[meter('gx'),meter('gy'),h],tolerance:preset.tolerance??.055,item}
    if(lift&&meter('lift')<=h)warning='抬升目标需高于初始中心。'
    if(!lift&&Math.hypot(num('sx')-num('gx'),num('sy')-num('gy'))<=cfg.env_kwargs.tolerance*100+Math.SQRT2*num('jitter'))warning='初始位置可能已在目标内，请拉开物体和靶心。'
    if(mesh&&(!val('visual')||!val('collision')))warning='请指定外观、碰撞网格。'
    if([...$('#tableInputs').querySelectorAll('input')].some(el=>el.offsetWidth&&(!el.value||!el.checkValidity())))warning='请检查数值范围及必填项。'
    if(cube&&shape==='box'&&2*h===cube.edge&&cube[objective]&&(!lift||meter('lift')<cube.max_lift)){
      Object.assign(cfg,{policy:'table',stop_on_done:false,steps:cube[objective]})
    }
    cfg.instruction={place:'Place the object on the target.',push:'Push the object to the target.',lift:'Lift the object.'}[objective]
  }
  const assets=[...spec.assets,...[robot].flat().flatMap(r=>registry.robots[r]?.assets||[])]
  $('#sourceText').textContent='已注册 · '+id+(assets.length?' · 依赖 '+[...new Set(assets)].join('、'):'')+'。注册信息不代表本机已安装全部资产或完成评测。'
  $('#notice').textContent=warning||(cfg.policy==='hold'?'仅预览环境。当前配置没有配套专家，默认在初始位置保持。':'已选脚本专家。更改布局或控制模式后，请先验证可达性和成功率。')
  $('#saveYaml').disabled=!!warning
  const yaml=Object.entries(cfg).map(([k,v])=>k+': '+JSON.stringify(v)).join('\n')+'\n'
  $('#yaml').textContent=yaml
 }
 const svg=$('#desk')
 let drag=null
 svg.onpointerdown=e=>{
   const marker=e.target.closest('[data-drag]')
   if(marker){drag=marker.dataset.drag;svg.setPointerCapture(e.pointerId)}
 }
 svg.onpointermove=e=>{
   if(!drag)return
   const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse())
   const set=(k,v,min,max)=>$('#'+drag+k).value=Math.max(min,Math.min(max,Math.round(2*v)/2))
   set('x',(p.x-440)/5.5,-68,32)
   set('y',(220-p.y)/5.5,-34,34)
   update()
 }
 svg.onlostpointercapture=()=>drag=null
 $('.workbench').oninput=e=>{
   if(e.target.id==='taskID'){chosenTask=val('taskID');options();return}
   if(e.target.id==='meshIndex'&&num('meshIndex')>=0){
     const file=meshes[num('meshIndex')]
     $('#modelRoot').value=file.root
     $('#visual').value=file.visual
     $('#collision').value=file.collision
   }
   if(e.target.id==='item')$('#edge').value=val('item')==='mesh'?8.2:4
   if(e.target.id==='robotID'&&chosenTask===tableID){
     chosenRobot=JSON.parse(val('robotID'))
     applyLayout(chosenRobot)
   }
   update()
 }
 $('#resetDesk').onclick=()=>render()
 $('#saveYaml').onclick=()=>{
   const a=document.createElement('a')
   a.href=URL.createObjectURL(new Blob([$('#yaml').textContent],{type:'text/yaml'}))
   a.download='scene.yaml';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000)
 }
 options()
}
