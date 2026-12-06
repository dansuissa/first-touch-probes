// Two paths, one target. Uses the unmodified Cannon.js v0.6.2 rigid-body engine.
// Run: node reach.js ; python render.py . No learned policy or human data.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const C = require("./cannon.js");
const dir = __dirname;
const dtDefault = 0.001;
const mass = 0.12;
const toolRadius = 0.014;
const toolZ = 0.065;
const endX = 0.375;
const startX = 0.04;
const duration = 1.2;

function piece(name, centre, halfSize, yaw, color) {
  return {name, centre, halfSize, yaw, color};
}

function partner(side) {
  const angle = -side * 0.64;
  return [
    piece("palm", [0.353,0,toolZ],[0.012,0.050,0.046],0,[216,157,108]),
    piece("forearm",[0.240,side*0.085,toolZ],[0.123,0.022,0.022],angle,[96,121,163]),
    ...[-0.025,-0.008,0.009,0.024].map((off,i) => {
      const length=0.031-Math.abs(i-1)*0.004;
      return piece("finger"+i,[0.353,off*1.4,toolZ+0.045+length],[0.008,0.008,length],0,[216,157,108]);
    })
  ];
}

function replay(t, range) {
  // Scripted motion, identical for both tested curves. Translates the whole
  // partner +y and then back during the reach.
  const phase = Math.min(1,Math.max(0,t / duration));
  return range * Math.sin(Math.PI*phase)**2;
}

function desired(t, bend) {
  const u=Math.min(1,t/duration);
  const d=u*u*(3-2*u);
  const rate=t<duration?6*u*(1-u)/duration:0;
  return {
    x:startX+(endX-startX)*d, y:bend*Math.sin(Math.PI*d),
    vx:(endX-startX)*rate, vy:bend*Math.PI*Math.cos(Math.PI*d)*rate
  };
}

function simulate(side,bend,range,dt,threshold,includePartner=true) {
  const world=new C.World();
  world.gravity.set(0,0,0);
  world.solver.iterations=30;
  world.defaultContactMaterial.friction=0;
  world.defaultContactMaterial.restitution=0;
  const geom=partner(side);
  const partnerBody=new C.Body({mass:0,type:C.Body.KINEMATIC});
  const shapeLabels=new Map();
  for (const p of geom) {
    const shape=new C.Box(new C.Vec3(...p.halfSize));
    const q=new C.Quaternion();
    q.setFromAxisAngle(new C.Vec3(0,0,1),p.yaw);
    partnerBody.addShape(shape,new C.Vec3(...p.centre),q);
    shapeLabels.set(shape.id,p.name);
  }
  if (includePartner) world.addBody(partnerBody);
  // A Cartesian stage with two independent translational DOFs and a spherical tip.
  const tool=new C.Body({mass,shape:new C.Sphere(toolRadius)});
  tool.position.set(startX,0,toolZ);
  tool.linearDamping=0;
  tool.angularDamping=0;
  tool.fixedRotation=true;
  tool.updateMassProperties();
  world.addBody(tool);
  const samples=[];
  let first=null;
  let peakFreeReaction=0;
  for (let k=0;k<=Math.ceil((duration+0.05)/dt);k++) {
    const t=k*dt;
    const ref=desired(t,bend);
    tool.force.set(220*(ref.x-tool.position.x)+10*(ref.vx-tool.velocity.x),
                   220*(ref.y-tool.position.y)+10*(ref.vy-tool.velocity.y),0);
    const old=tool.velocity.clone(), force=tool.force.clone();
    const y=replay(t,range);
    partnerBody.position.set(0,y,0);
    partnerBody.velocity.set(0,(replay(t+dt,range)-y)/dt,0);
    partnerBody.aabbNeedsUpdate=true;
    world.step(dt);
    if (Math.abs(tool.position.z-toolZ)>1e-7) throw Error('stage left its working plane');
    const fx=mass*(tool.velocity.x-old.x)/dt-force.x;
    const fy=mass*(tool.velocity.y-old.y)/dt-force.y;
    const reaction=Math.hypot(fx,fy);
    if (world.contacts.length===0) peakFreeReaction=Math.max(peakFreeReaction,reaction);
    const labels=[];
    let normal=null, point=null;
    for(const ct of world.contacts) {
      if (!ct.enabled) continue;
      const lab=shapeLabels.get(ct.si.id) || shapeLabels.get(ct.sj.id);
      if(lab && !labels.includes(lab)) labels.push(lab);
      if(lab) {
        const toolIsFirst=ct.bi===tool;
        const b=toolIsFirst?ct.bj:ct.bi, offset=toolIsFirst?ct.rj:ct.ri;
        normal=[ct.ni.x,ct.ni.y,ct.ni.z];
        point=[b.position.x+offset.x,b.position.y+offset.y,b.position.z+offset.z];
      }
    }
    if (k%Math.round(0.01/dt)===0) samples.push([t+dt,tool.position.x,tool.position.y,toolZ,y]);
    if (!first && labels.length>0 && reaction>=threshold) {
      first={time:t+dt, label:labels.length===1?labels[0]:"ambiguous", reaction,
             toolCentre:[tool.position.x,tool.position.y,toolZ], contactPoint:point, normal, partnerY:y};
      break;
    }
  }
  return {side,bend,range,dt,threshold,first,samples,peakFreeReaction,
          finalToolCentre:[tool.position.x,tool.position.y,tool.position.z]};
}

const runs=[];
for (const side of [-1,1]) {
  for (const range of [0,0.012]) {
    for (const bend of [-0.09,0.09]) runs.push(simulate(side,bend,range,dtDefault,0.1));
  }
}
const sensitivity=[];
for(const dt of [0.0005,0.001,0.002]) for(const thresh of [0.05,0.1,0.5]) {
  for(const r of runs) {
    const data=simulate(r.side,r.bend,r.range,dt,thresh);
    if(!data.first || data.first.label!==r.first?.label) throw Error("unstable first contact");
    sensitivity.push({side:r.side,bend:r.bend,range:r.range,dt,threshold:thresh,label:data.first.label,time:data.first.time});
  }
}
if(!runs.every(r=>r.first?.label===(r.side*r.bend>0?"forearm":"palm"))) throw Error("unanticipated outcome");
const freeSpace=[-0.09,0.09].map(bend=>{
  const r=simulate(-1,bend,0,dtDefault,0.1,false);
  const endpointError=Math.hypot(r.finalToolCentre[0]-endX,r.finalToolCentre[1]);
  if (r.first || endpointError>0.002 || r.peakFreeReaction>1e-6) throw Error("free-space control failed");
  return {bend,endpointError,peakResidualNewton:r.peakFreeReaction};
});
const output={engine:"Cannon.js "+C.version,start:[startX,0,toolZ],endpoint:[endX,0,toolZ],
    duration,mass,toolRadius,sceneMinus:partner(-1),scenePlus:partner(1),runs,sensitivity,freeSpace};
fs.writeFileSync(path.join(dir,"runs.json"),JSON.stringify(output,null,1));
console.table(runs.map(r=>({forearm_side:r.side,replay_m:r.range,bend_m:r.bend,first:r.first.label,time_s:r.first.time.toFixed(3),reaction_N:r.first.reaction.toFixed(3)})));
console.log("All 72 timestep/threshold checks agree.");
