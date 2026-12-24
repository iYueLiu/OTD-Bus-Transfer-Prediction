"use strict";
const names={xian:"Xi’an",santiago:"Santiago",salvador:"Salvador"};
const sections={
  geometry:["Figs. 2, 4 & 5","Transfer locations by OD distance"],
  orientation:["Fig. 3 · Gaussian example","Expected loss under axis alignment"],
  composition:["Figs. 6 & 7 · Evaluation week","Sensitivity to journey bearings"],
  calibration:["Figs. 8 & 9 · Paired draws","Forecast gains with local data"]
};
let city="santiago",active="geometry",cursors={};
const dataset=()=>OTD.cities[city];
const counts=[...by("counts").children];
const range=(x,a,b)=>Math.min(b,Math.max(a,x));
document.querySelector(".density").style.background="linear-gradient(90deg,"+OTD.palette.join(",")+")";
put("peak",OTD.peak.toFixed(1));
function geometry(rebuild){
  const d=dataset(),[km,off,beyond]=d.length[val("len")];
  if(rebuild){
    observed(city,d);
    put("observedCity",names[city]);
    cursors.exceedance=profile("exceedance",2);
    cursors.offset=profile("offset",1);
  }
  cursors.exceedance(val("len"));
  cursors.offset(val("len"));
  put("lenO",km.toFixed(2)+" km");
  by("len").setAttribute("aria-valuetext",by("lenO").textContent);
  put("bearingO",val("bearing")+"°");
  by("bearing").disabled=by("align").checked;
  travel(km);
  put("off",off.toFixed(3)+" km");
  put("outside",(100*beyond).toFixed(2)+"%");
  put("distanceText","For journeys near "+km.toFixed(2)+" km in "+names[city]+", "+(100*beyond).toFixed(2)+"% of second boardings project beyond O or D. The mean perpendicular distance to the OD line is "+off.toFixed(3)+" km. Both estimates average over bearings.");
}
function composition(rebuild){
  const d=dataset(),i=val("rad")+40,j=val("tan");
  const [t,dr,ob,pred]=d.radial[i],[s,gap,a,b]=d.mixes[j];
  if(rebuild){
    const limit=1000*Math.max(...d.radial.concat(d.mixes).flatMap(row=>row.slice(2).map(Math.abs)));
    for(const [id,rows,index] of [["radial",d.radial,i],["paired",d.mixes,j]]){
      const min=rows[0][1],max=rows.at(-1)[1];
      const series=[teal,red].map((color,c)=>({color,points:rows.map(row=>[(row[1]-min)/(max-min),1000*row[2+c]])}));
      const ticks=[0,.25,.5,.75,1].map(q=>[q,(min+q*(max-min)).toFixed(3)]);
      cursors[id]=chart(id,series,index,ticks,"Bearing discrepancy","Change in G₂₃ · 10⁻³ nats / journey",limit);
    }
  }
  cursors.radial(i);cursors.paired(j);
  put("radO",fmt(t,3));put("tanO",s.toFixed(3));
  by("rad").setAttribute("aria-valuetext",fmt(t,3));
  by("tan").setAttribute("aria-valuetext",s.toFixed(3));
  put("obs","Observed "+fmt(ob*1000,3));put("pred","Predicted "+fmt(pred*1000,3));
  put("plus","Mix A "+fmt(a*1000,3));put("minus","Mix B "+fmt(b*1000,3));
  put("gap",gap.toFixed(5));put("difference",Math.abs(a-b).toFixed(5));
  put("mixText","In "+names[city]+", G₂₃ is "+(d.base+a).toFixed(5)+" for mix A and "+(d.base+b).toFixed(5)+" for mix B, compared with "+d.base.toFixed(5)+" nats per journey for the original mix.");
}
function calibration(rebuild){
  const d=dataset(),n=val("n");
  if(rebuild){
    for(const [id,k,c] of [["u",1,teal],["g",4,blue]]){
      const ticks=[0,5,25,100,500,5000].map(v=>[logN(v),v.toLocaleString("en-US")]);
      const points=d.updates.map(row=>[logN(row[0]),row[k],row[k+1]]);
      cursors[id]=chart(id,[{color:c,points}],n,ticks,"Local journeys · n","Gain · nats / journey");
    }
    const cell=r=>fmt(r[1],4)+" ± "+r[2].toFixed(4);
    by("training").innerHTML=d.inside.map((row,i)=>`<tr><td>${row[0].toLocaleString("en-US")}</td><td>${cell(d.outside[i])}</td><td>${cell(row)}</td></tr>`).join("");
  }
  cursors.u(n);cursors.g(n);
  const [,u,us,w,g,gs]=d.updates[n];
  by("number").value=n;
  counts.forEach(b=>b.setAttribute("aria-pressed",n===Number(b.textContent.replace(",",""))));
  put("uSD","SD "+us.toFixed(5));put("gSD","SD "+gs.toFixed(5));
  put("uVal",fmt(u));put("gVal",fmt(g));
  by("uVal").style.color=u<0?red:teal;
  const info=n===0?"Both forecasts use only the two source cities.":"Calibration "+(u<0?"raises":"lowers")+" mean M3 loss. Loss falls in "+w+" of 50 draws.";
  put("updateText",names[city]+" · "+info+" Mean U₃ stays positive from n = "+d.turn+" through 5,000 in this experiment.");
}
function draw(rebuild=false){
  for(const button of by("city").children)button.setAttribute("aria-pressed",button.dataset.city===city);
  ({geometry,orientation,composition,calibration})[active](rebuild);
}
function openModule(id){
  active=Object.hasOwn(sections,id)?id:"geometry";
  for(const key of Object.keys(sections))by(key).hidden=key!==active;
  document.querySelectorAll("nav a").forEach(a=>{
    const selected=a.hash==="#"+active;
    a.classList.toggle("active",selected);
    if(selected)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current");
  });
  by("city").hidden=active==="orientation";
  if(active!=="orientation")by(active).querySelector("aside").prepend(by("city"));
  put("ref",sections[active][0]);put("question",sections[active][1]);
  draw(true);
}
document.querySelectorAll("nav a").forEach(a=>a.onclick=e=>{
  e.preventDefault();
  if(location.hash!==a.hash)history.pushState(null,"",a.hash);
  openModule(a.hash.slice(1));
});
window.onpopstate=()=>{
  if(location.hash!=="#notes")openModule(location.hash.slice(1));
};
for(const b of by("city").children)b.onclick=()=>{city=b.dataset.city;draw(true)};
for(const input of document.querySelectorAll("input:not([type=number])"))input.oninput=()=>draw();
by("number").oninput=e=>{
  if(e.target.value!=="" && e.target.validity.valid){by("n").value=e.target.value;draw()}
};
by("number").onchange=e=>{by("n").value=range(Math.round(Number(e.target.value)),0,5000);draw()};
for(const b of counts)b.onclick=()=>{by("n").value=Number(b.textContent.replace(",",""));draw()};
[...by("cases").children].forEach((b,i)=>b.onclick=()=>{
  if(i===3)by("spread").value=0;
  else{
    if(val("spread")===0)by("spread").value=2;
    if(val("ratio")===1)by("ratio").value=4;
    if(i===2)by("omega").value=2*Math.round(val("omega")/2);
    by("gamma").value=[0,val("omega"),val("omega")/2][i];
  }
  draw();
});
by("reset").onclick=()=>{
  if(active==="geometry")candidate=[-.15,.12];
  for(const el of by(active).querySelectorAll("input")){el.value=el.defaultValue;el.checked=el.defaultChecked}
  if(active!=="orientation")city="santiago";
  draw(true);
};
by("travel").onclick=e=>{
  const point=new DOMPoint(e.clientX,e.clientY).matrixTransform(by("travel").getScreenCTM().inverse());
  const length=dataset().length[val("len")][0],angle=by("align").checked?0:val("bearing")*deg;
  const x=point.x-243,y=139-point.y;
  if(Math.abs(x)>200||Math.abs(y)>125)return;
  const unit=Math.max(4,length*.7)/125/length;
  candidate=[(x*Math.cos(angle)+y*Math.sin(angle))*unit,(y*Math.cos(angle)-x*Math.sin(angle))*unit];
  travel(length);
};
const map=by("angleMap");
function drag(e){
  const pt=new DOMPoint(e.clientX,e.clientY).matrixTransform(map.getScreenCTM().inverse());
  by("omega").value=range(Math.round((pt.x-62)*180/397),0,180);
  by("gamma").value=range(Math.round((250-pt.y)*180/231),0,180);
  draw();
}
map.onpointerdown=e=>{map.setPointerCapture(e.pointerId);drag(e)};
map.onpointermove=e=>{if(map.hasPointerCapture(e.pointerId))drag(e)};
openModule(location.hash.slice(1));
if(Object.hasOwn(sections,location.hash.slice(1)))window.addEventListener("load",()=>window.scrollTo(0,0));
