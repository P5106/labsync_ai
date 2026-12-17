let studentSessionToken=localStorage.getItem('predictlab_student_session')||null;
let professorRefreshTimer=null;

function chooseRole(role){
 document.getElementById('roleChooser').classList.add('hidden');
 if(role==='student'){
   document.getElementById('studentScreen').classList.remove('hidden');
   restoreStudentSession();
 }else{
   document.getElementById('professorScreen').classList.remove('hidden');
   loadStudentSessions();
   if(!professorRefreshTimer) professorRefreshTimer=setInterval(loadStudentSessions,15000);
 }
}
function backToRoles(){
 document.getElementById('studentScreen').classList.add('hidden');
 document.getElementById('roleChooser').classList.remove('hidden');
 document.getElementById('studentError').textContent='';
}
function formatTime(iso){
 if(!iso)return '—';
 const d=new Date(iso); if(Number.isNaN(d.getTime()))return iso;
 return d.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});
}
function duration(login,logout){
 const a=new Date(login).getTime(), b=logout?new Date(logout).getTime():Date.now();
 if(!Number.isFinite(a)||!Number.isFinite(b))return '—';
 let mins=Math.max(0,Math.floor((b-a)/60000));
 const h=Math.floor(mins/60), m=mins%60;
 return h?`${h}h ${m}m`:`${m}m`;
}
function renderStudentSession(x){
 document.getElementById('studentLoginView').classList.add('hidden');
 document.getElementById('studentWorkspace').classList.remove('hidden');
 document.getElementById('studentWelcome').textContent=`Welcome, ${x.student_name}`;
 document.getElementById('sessionStudent').textContent=x.student_name;
 document.getElementById('sessionId').textContent=x.student_id;
 document.getElementById('sessionPc').textContent=x.pc_id;
 document.getElementById('sessionLogin').textContent=formatTime(x.login_time);
}
async function restoreStudentSession(){
 if(!studentSessionToken)return;
 try{
  const r=await fetch('/api/student/current/'+encodeURIComponent(studentSessionToken));
  if(!r.ok)throw new Error();
  const x=await r.json();
  if(x.status==='Active') renderStudentSession(x); else localStorage.removeItem('predictlab_student_session');
 }catch(e){localStorage.removeItem('predictlab_student_session');}
}
document.addEventListener('DOMContentLoaded',()=>{
 const form=document.getElementById('studentLoginForm');
 if(form)form.addEventListener('submit',async e=>{
  e.preventDefault();
  const error=document.getElementById('studentError'); error.textContent='';
  const button=form.querySelector('button[type="submit"]'); button.disabled=true; button.textContent='Logging in...';
  try{
   const r=await fetch('/api/student/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({student_name:document.getElementById('studentName').value,student_id:document.getElementById('studentId').value,pc_id:document.getElementById('pcNumber').value})});
   const data=await r.json();
   if(!r.ok)throw new Error(data.error||'Login failed');
   studentSessionToken=data.session_token; localStorage.setItem('predictlab_student_session',studentSessionToken); renderStudentSession(data);
  }catch(err){error.textContent=err.message;}
  finally{button.disabled=false;button.textContent='Login to Lab';}
 });
});
async function studentLogout(){
 if(!studentSessionToken)return backToRoles();
 if(!confirm('Are you sure you have completed your work and want to logout?'))return;
 try{
  const r=await fetch('/api/student/logout',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({session_token:studentSessionToken})});
  const data=await r.json(); if(!r.ok)throw new Error(data.error||'Logout failed');
  studentSessionToken=null; localStorage.removeItem('predictlab_student_session');
  document.getElementById('studentWorkspace').classList.add('hidden');
  document.getElementById('studentLoginView').classList.remove('hidden');
  document.getElementById('studentLoginForm').reset();
  document.getElementById('studentError').textContent='Logout successful. You may now shut down the computer.';
 }catch(e){alert(e.message);}
}
async function loadStudentSessions(){
 try{
  const r=await fetch('/api/student/sessions'); if(!r.ok)return;
  const rows=await r.json();
  const active=rows.filter(x=>x.status==='Active');
  document.getElementById('activeStudentCount').textContent=active.length+' Active';
  document.getElementById('usageTable').innerHTML=rows.map(x=>`<tr><td><span class="pc-name">${x.pc_id}</span></td><td>${escapeHtml(x.student_name)}</td><td>${escapeHtml(x.student_id)}</td><td>${formatTime(x.login_time)}</td><td>${formatTime(x.logout_time)}</td><td>${duration(x.login_time,x.logout_time)}</td><td><span class="usage-status ${x.status==='Active'?'session-active':'session-loggedout'}">${x.status}</span></td></tr>`).join('')||'<tr><td colspan="7" class="empty">No student sessions recorded yet.</td></tr>';
 }catch(e){console.error(e);}
}
function escapeHtml(value){return String(value??'').replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));}

let pcs=[];
async function simulate(){
 const btn=document.querySelector('.simulate-btn');
 const original=btn.innerHTML;
 btn.disabled=true;
 btn.innerHTML='<span>↻</span> Analyzing...';
 try{
   const response=await fetch('/api/simulate',{
     method:'POST',
     headers:{'Content-Type':'application/json'},
     body:JSON.stringify({})
   });
   if(!response.ok){
     const text=await response.text();
     throw new Error('Server returned '+response.status+' '+text);
   }
   pcs=await response.json();
   if(!Array.isArray(pcs)) throw new Error('Invalid server response');
   render();
   if(pcs.length) show(pcs[0].pc_id);
 }catch(error){
   console.error(error);
   alert('Could not analyze the 50 PCs. Make sure Flask is running and that you opened the current project folder.\n\nError: '+error.message);
 }finally{
   btn.disabled=false;
   btn.innerHTML=original;
 }
}
async function load(){try{const r=await fetch('/api/pcs');pcs=await r.json();render();}catch(e){}}
function cls(s){return s.replace(' ','');}
function render(){
 document.getElementById('total').textContent=pcs.length;
 document.getElementById('healthy').textContent=pcs.filter(x=>x.status==='Healthy').length;
 document.getElementById('risk').textContent=pcs.filter(x=>x.status==='At Risk').length;
 document.getElementById('critical').textContent=pcs.filter(x=>x.status==='Critical').length;
 const queue=pcs.filter(x=>x.status!=='Healthy').sort((a,b)=>b.risk-a.risk);
 document.getElementById('queueCount').textContent=queue.length;
 document.getElementById('table').innerHTML=pcs.sort((a,b)=>b.risk-a.risk).map(x=>`
 <tr class="row" onclick="show('${x.pc_id}')">
 <td><span class="pc-name">${x.pc_id}</span></td><td>${x.temperature}°C</td><td>${x.cpu_usage}%</td><td>${x.ram_usage}%</td><td>${x.disk_health}%</td><td>${x.system_errors}</td><td class="risk-value">${x.risk}%</td>
 <td><span class="status ${cls(x.status)}">${x.status}</span></td></tr>`).join('') || '<tr><td colspan="8" class="empty">Click <b>Analyze 50 PCs</b> to start.</td></tr>';
 document.getElementById('queueList').innerHTML=queue.map(x=>`
 <div class="queue-item" onclick="show('${x.pc_id}')">
  <div class="queue-top"><span class="queue-pc">${x.pc_id}</span><span class="queue-risk">${x.risk}%</span></div>
  <div class="queue-sub"><span>${x.priority} priority</span><span class="status ${cls(x.status)}">${x.status}</span></div>
  <div class="queue-action">${(x.recommendations&&x.recommendations[0])||'Schedule preventive maintenance'}</div>
 </div>`).join('') || '<div class="empty-card">No machines require maintenance.</div>';
}
function show(id){
 const x=pcs.find(p=>p.pc_id===id); if(!x)return;
 document.getElementById('detailsContent').innerHTML=`
 <div class="details-content">
  <div>
   <div class="section-label">${x.pc_id} · FAILURE RISK</div>
   <div class="detail-risk">${x.risk}%</div>
   <span class="status ${cls(x.status)} detail-status">${x.status} · ${x.priority} priority</span>
   <div class="metrics">
    <div class="metric"><b>${x.temperature}°C</b><span>Temperature</span></div>
    <div class="metric"><b>${x.cpu_usage}%</b><span>CPU</span></div>
    <div class="metric"><b>${x.ram_usage}%</b><span>RAM</span></div>
    <div class="metric"><b>${x.disk_health}%</b><span>Disk health</span></div>
   </div>
  </div>
  <div class="factors">
   <div class="section-label">Why is this machine at risk?</div>
   ${(x.reasons&&x.reasons.length?x.reasons:['System indicators are being monitored']).map(r=>`<div class="factor">⚠ <span>${r}</span></div>`).join('')}
   <div class="section-label" style="margin-top:15px">Recommended actions</div>
   <ul class="recommendations">${(x.recommendations||['Continue monitoring']).map(r=>`<li>${r}</li>`).join('')}</ul>
  </div>
 </div>`;
 document.getElementById('details').scrollIntoView({behavior:'smooth',block:'nearest'});
}
load();
