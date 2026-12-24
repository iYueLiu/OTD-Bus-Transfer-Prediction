"use strict";
const by = id => document.getElementById(id);
const put = (id,s) => by(id).textContent=s;
const val = id => Number(by(id).value);
const fmt = (n,k=5) => (n<0 && Math.abs(n)>=.5*10**(-k)?"−":n>0 && n>=.5*10**(-k)?"+":"")+Math.abs(n).toFixed(k);
const navy="#1c252d", blue="#005a9c", red="#bd401b", teal="#00766a", rule="#d6dcdf";
const deg=Math.PI/180, logN=n=>Math.log1p(n)/Math.log1p(5000);
const line=(x,y,u,v,color=rule,width=1,dash="")=>`<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${color}" stroke-width="${width}" stroke-dasharray="${dash}"/>`;
const txt=(x,y,s,anchor="middle",color="#3e4951",extra="")=>`<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${color}" ${extra}>${s}</text>`;
const dot=(x,y,c,r=5)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="white" stroke-width="1.8"/>`;
const image=(url,x,y,w,h)=>`<image href="${url}" x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="none"/>`;
const grid=(w,h,fn)=>{
  const c=document.createElement("canvas");c.width=w;c.height=h;
  const ctx=c.getContext("2d"), a=ctx.createImageData(w,h);
  for(let j=0;j<h;j++)for(let i=0;i<w;i++){
    const rgb=fn(i,j);
    a.data.set([...rgb,255],4*(j*w+i));
  }
  ctx.putImageData(a,0,0);
  return c.toDataURL();
};
function palette(colors){
  const rgb=colors.map(c=>[1,3,5].map(i=>parseInt(c.slice(i,i+2),16)));
  return value=>{
    const t=Math.max(0,Math.min(1,value))*(rgb.length-1),i=Math.min(rgb.length-2,Math.floor(t));
    return rgb[i].map((v,j)=>v+(t-i)*(rgb[i+1][j]-v));
  };
}
const paint=palette(OTD.palette);
const coolWarm=palette(["#3063ab","#f6f8f6","#c44828"]);
const angleField=grid(460,300,(i,j)=>{
  const a=Math.PI*i/459,b=Math.PI*(1-j/299);
  return coolWarm(.5+.5*Math.sin(a)*Math.sin(2*b-a));
});
const clouds={};
function observed(city,d){
  if(!clouds[city]){
    const pixels=atob(d.density);
    clouds[city]=grid(200,176,(x,y)=>paint(pixels.charCodeAt(200*y+x)/255));
  }
  let svg=image(clouds[city],92,8,300,264);
  for(let i=-2;i<=2;i++){
    svg+=txt(242+i*60,290,i/2)+txt(84,145-i*60,i/2,"end");
  }
  svg+=line(182,140,302,140,navy,1.4,"4 3");
  for(const [x,label] of [[182,"O"],[302,"D"]]){
    svg+=dot(x,140,navy)+txt(x,125,label,"middle",navy,'font-weight="bold" stroke="white" stroke-width="3" paint-order="stroke"');
  }
  by("cloud").innerHTML=svg+txt(242,309,"Along OD (OD lengths)")+txt(39,140,"Across OD (OD lengths)","middle",navy,'transform="rotate(-90 39 140)"');
}

// Use the actual abscissae. In particular, the paired mixtures are unevenly spaced.
function linkCurve(id,input,positions){
  const plot=by(id);
  function select(e){
    const x=new DOMPoint(e.clientX,e.clientY).matrixTransform(plot.getScreenCTM().inverse()).x;
    let index=0;
    for(let i=1;i<positions.length;i++){
      if(Math.abs(positions[i]-x)<Math.abs(positions[index]-x))index=i;
    }
    const next=index+Number(by(input).min);
    if(val(input)!==next){
      by(input).value=next;
      draw();
    }
  }
  plot.onpointerdown=e=>{plot.setPointerCapture(e.pointerId);select(e)};
  plot.onpointermove=e=>{if(plot.hasPointerCapture(e.pointerId))select(e)};
}

// Fig. 5. Use the same axes and direct labels across cities.
function profile(id,column){
  const share=column===2;
  const x=km=>49+340*(km-1)/19;
  const y=v=>133-120*v/(share ? 0.5 : 2);
  const rows=OTD.cities[city].length;
  let s="";
  for(const v of (share?[0,.1,.2,.3,.4,.5]:[0,.5,1,1.5,2])){
    s+=line(x(1),y(v),x(20),y(v))+txt(42,y(v)+5,share?Math.round(v*100)+"%":v.toFixed(1),"end");
  }
  for(const km of [1,5,10,15,20])s+=txt(x(km),152,km);
  s+=txt(219,174,"OD distance (km)");
  const order=Object.keys(names).filter(c=>c!==city).concat(city);
  for(const c of order){
    const data=OTD.cities[c].length,selected=c===city;
    const path=data.map(row=>x(row[0]).toFixed(2)+","+y(row[column]).toFixed(2)).join(" ");
    const end=y(data.at(-1)[column]);
    const labelY=share?{xian:128,santiago:107,salvador:86}[c]:{xian:17,santiago:38,salvador:59}[c];
    const ink=selected?blue:"#5a646c",stroke=selected?blue:"#a2acb3";
    s+=`<polyline points="${path}" fill="none" stroke="${stroke}" stroke-width="${selected?3.3:1.8}"/>`;
    s+=line(x(data.at(-1)[0]),end,403,labelY,stroke,1.4);
    s+=txt(407,labelY+5,names[c],"start",ink,selected?'font-weight="bold"':"");
  }
  by(id).innerHTML=s+'<g class="cursor"></g>';
  linkCurve(id,"len",rows.map(row=>x(row[0])));
  return i=>{
    const pos=x(rows[i][0]);
    by(id).querySelector(".cursor").innerHTML=line(pos,9,pos,133,navy,1.2,"3 3")+dot(pos,y(rows[i][column]),blue,6);
  };
}

// Conditional means, inverse covariances and length-specific weights of synthetic M3.
function conditional(length){
  const r=Math.log(length/Math.sqrt(20));
  return OTD.synthetic.flatMap(g=>{
    const w=g.weight.map((v,i)=>{
      const variance=g.cov[i][2][2];
      return v*Math.exp(-.5*(r-g.mean[i][2])**2/variance)/Math.sqrt(variance);
    });
    const sum=w.reduce((a,b)=>a+b);
    return g.mean.map((m,i)=>{
      const c=g.cov[i],v=c[2][2],delta=(r-m[2])/v;
      const a=c[0][0]-c[0][2]**2/v,b=c[1][1]-c[1][2]**2/v,h=c[0][1]-c[0][2]*c[1][2]/v,det=a*b-h*h;
      return [Math.sqrt(20)*(m[0]+c[0][2]*delta),Math.sqrt(20)*(m[1]+c[1][2]*delta),
         b/(40*det),a/(40*det),-2*h/(40*det),w[i]/sum/(80*Math.PI*Math.sqrt(det))];
    });
  });
}
function syntheticDensity(bank,x,y){
  let s=0;
  for(const [mx,my,a,b,h,p] of bank){
    const u=x-mx,v=y-my;
    s+=p*Math.exp(-(a*u*u+b*v*v+h*u*v));
  }
  return s;
}
let candidate=[-.15,.12];
function travel(length){
  const scaled=by("scale").checked,aligned=by("align").checked;
  const angle=aligned?0:val("bearing")*deg,ca=Math.cos(angle),sa=Math.sin(angle);
  const bank=conditional(length),radius=Math.max(4,length*.7),unit=radius/125;
  const pixels=new Float64Array(400*250);
  let peak=0;
  for(let j=0;j<250;j++)for(let i=0;i<400;i++){
    const x=(i-199.5)*unit,y=(124.5-j)*unit;
    const p=syntheticDensity(bank,x*ca+y*sa,y*ca-x*sa);
    pixels[400*j+i]=p;
    peak=Math.max(peak,p);
  }
  const surface=grid(400,250,(i,j)=>paint(Math.sqrt(pixels[j*400+i]/peak)));
  let s=image(surface,43,14,400,250);
  s+=line(43,139,443,139,"#678892",.8,"2 4")+line(243,14,243,264,"#678892",.8,"2 4");
  const dx=ca*length/2/unit,dy=-sa*length/2/unit;
  s+=line(243-dx,139-dy,243+dx,139+dy,navy,2,"5 4");
  for(const sign of [-1,1]){
    const x=243+sign*dx,y=139+sign*dy;
    s+=dot(x,y,navy,5.5)+txt(x,y-12,sign===1?"D":"O","middle",navy,'font-weight="bold" stroke="white" stroke-width="3" paint-order="stroke"');
  }
  const f=scaled?length:1;
  for(const k of [-1,0,1]){
    s+=txt(243+125*k,282,(k*radius/f).toFixed(2))+txt(38,143-125*k,(k*radius/f).toFixed(2),"end");
  }
  const [xi,eta]=candidate;
  const tx=243+(xi*ca-eta*sa)*length/unit,ty=139-(xi*sa+eta*ca)*length/unit;
  if(tx>=43 && tx<=443 && ty>=14 && ty<=264){
    s+=dot(tx,ty,red,5)+txt(tx,ty-11,"T","middle",red,'font-weight="bold" stroke="white" stroke-width="3" paint-order="stroke"');
  }
  put("candidate","T = ("+xi.toFixed(2)+", "+eta.toFixed(2)+") in OTD  ·  "+syntheticDensity(bank,xi*length,eta*length).toPrecision(3)+" / km²");
  by("travel").innerHTML=s+txt(243,305,(aligned?"Along OD":"Easting")+" from midpoint"+(scaled?" / L":" (km)"));
  put("units",(aligned?"Aligned":"Geographic")+" · "+(scaled?"OD lengths":"km"));
  put("maxDensity","Grid peak "+(peak*f*f).toFixed(3)+(scaled?" per unit²":" / km²"));
}
function orientation(){
  const w=val("omega"),g=val("gamma"),ratio=val("ratio"),spread=val("spread");
  const factor=Math.sin(w*deg)*Math.sin((2*g-w)*deg),gain=.5*(1-1/ratio)*spread*factor;
  for(const id of ["omega","gamma","ratio","spread"])put(id+"O",val(id)+(id==="gamma"||id==="omega"?"°":""));
  let s="";
  for(let k=-4;k<=4;k++)s+=line(240+k*40,14,240+k*40,280,"#ecf1f2");
  for(let k=-3;k<=3;k++)s+=line(50,147+k*40,430,147+k*40,"#ecf1f2");
  const ellipse=(a,c,dash)=>`<g transform="translate(240 147) rotate(${-a})"><ellipse rx="106" ry="${106/Math.sqrt(ratio)}" fill="${c}" fill-opacity=".08" stroke="${c}" stroke-width="2.5" stroke-dasharray="${dash}"/>${line(-127,0,127,0,c,2,dash)}</g>`;
  s+=ellipse(0,blue,"7 4")+ellipse(w,red,"");
  if(spread>0)s+=`<g transform="translate(240 147) rotate(${-g})">${line(-139,0,139,0,navy,2.8,"11 3 2 3")}</g>`;
  s+=dot(240,147,navy,4);
  for(const i of [-1,1]){
    const x=240+i*124*Math.cos(w*deg),y=147-i*124*Math.sin(w*deg);
    s+=dot(x,y,red)+txt(x+12,y+4,i===1?"D":"O","start",red,'font-weight="bold" stroke="white" stroke-width="3" paint-order="stroke"');
  }
  by("axes").innerHTML=s;
  const X=x=>62+397*x/180,Y=y=>250-231*y/180;
  s=image(angleField,62,19,397,231);
  for(const t of [0,45,90,135,180])s+=txt(X(t),268,t+"°")+txt(55,Y(t)+4,t+"°","end");
  s+=txt(262,289,"OD axis ω")+txt(16,135,"Target axis γ","middle",navy,'transform="rotate(-90 16 135)"');
  for(const t of [0,90])s+=line(X(0),Y(t),X(180),Y(t+90),navy,1.6,"5 4");
  by("angleMap").innerHTML=s+line(X(w),250,X(w),Y(g),navy,1,"2 2")+line(62,Y(g),X(w),Y(g),navy,1,"2 2")+dot(X(w),Y(g),navy,6);
  put("factor",fmt(factor,3));put("law",fmt(gain,4));
  put("verdict",Math.abs(gain)<1e-10?"The two forecasts have equal expected loss.":gain>0?"The OD axis is closer to the target axis. Aligning the forecast reduces expected log loss.":"The fixed axis is closer to the target axis. Turning the forecast toward OD increases expected log loss.");
}

// Paths and standard-deviation ribbons use the measured grid, including n = 0.
function chart(id,series,at,ticks,title,unit,limit=0){
  const x=v=>73+383*v;
  let low=-limit,high=limit;
  for(const {points} of series)for(const [,v,e=0] of points){low=Math.min(low,v-e);high=Math.max(high,v+e);}
  const pad=.07*(high-low)||1;
  high+=pad;low-=pad;
  const y=v=>249-219*(v-low)/(high-low);
  let s=txt(73,16,unit,"start");
  const step=10**Math.floor(Math.log10((high-low)/4));
  const tick=[1,2,2.5,5,10].find(i=>i*step>=(high-low)/5)*step;
  for(let i=Math.ceil(low/tick);i<=Math.floor(high/tick);i++){
    const v=tick*i;
    s+=line(73,y(v),456,y(v),i?rule:"#869da4",i?1:1.4)+txt(65,y(v)+4,Number(v.toPrecision(4)),"end");
  }
  for(const [t,label] of ticks)s+=txt(x(t),267,label);
  s+=txt(267,290,title);
  for(const {points,color} of series){
    const path=(rows,sign)=>rows.map(([t,v,e=0])=>x(t).toFixed(2)+","+y(v+sign*e).toFixed(2)).join(" ");
    if(points[0].length===3)s+=`<polygon points="${path(points,1)} ${path([...points].reverse(),-1)}" fill="${color}" opacity=".16"/>`;
    s+=`<polyline points="${path(points,0)}" fill="none" stroke="${color}" stroke-linejoin="round" stroke-width="2.6"/>`;
  }
  by(id).innerHTML=s+'<g class="cursor"></g>';
  linkCurve(id,{radial:"rad",paired:"tan",u:"n",g:"n"}[id],series[0].points.map(p=>x(p[0])));
  const cursor=i=>{
    const pos=x(series[0].points[i][0]);
    let layer=line(pos,30,pos,249,navy,1.2,"3 3");
    for(const {points,color} of series)layer+=dot(pos,y(points[i][1]),color,5.6);
    by(id).querySelector(".cursor").innerHTML=layer;
  };
  cursor(at);
  return cursor;
}
