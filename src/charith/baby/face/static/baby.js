import {vec, clamp, ease} from "./meshes.js";

const down = vec(0,-1,0), rad = Math.PI/180;
const rest = side => vec(side*.18,.035,.118);

function makeArm(find, side) {
  const suffix = side<0 ? "_L" : "_R";
  const part = id => find(id+suffix);
  return {joint:part("Upper").position.clone(), side, upper:part("Upper"),
    lower:part("Lower"), hand:part("Palm"), thumb:part("Thumb"),
    fingers:[0,1,2,3].map(i=>part("D"+i))};
}

function bone(object,a,b,length) {
  const axis=b.clone().sub(a);
  object.position.copy(a);
  object.scale.y=axis.length()/length;
  object.quaternion.setFromUnitVectors(down,axis.normalize());
}

function poseArm(arm,goal,grip) {
  const {side,joint,hand}=arm;
  const axis=goal.clone().sub(joint);
  const dist=clamp(axis.length(),.024,.254);
  axis.normalize();
  hand.position.copy(joint).addScaledVector(axis,dist);
  const bend=vec(side,-.5,-.65).projectOnPlane(axis).normalize();
  const elbow=joint.clone().lerp(hand.position,.5)
    .addScaledVector(bend,Math.sqrt(.128**2-(dist/2)**2));
  bone(arm.upper,joint,elbow,.115);
  bone(arm.lower,elbow,hand.position,.114);
  hand.rotation.order="ZXY";
  hand.rotation.set(-1.09+grip*.49,side*.18,-side*(.15+grip*1.16));
  arm.thumb.rotation.z=-side*(.79-grip*.36);
  arm.fingers.forEach((finger,i)=>{
    finger.rotation.x=.14+grip*.48;
    finger.rotation.z=side*(i-1.5)*(.116-.089*grip);
  });
}

export class Baby {
  constructor(model) {
    const find = id => model.getObjectByName(id);
    this.root = find("Charith");
    this.root.userData.id = "baby";
    this.torso = find("Body");
    this.head = find("Head");
    this.face = find("Face");
    this.eyes = [find("Eye_L"),find("Eye_R")];
    this.arms = [-1,1].map(side => makeArm(find,side));
    this.clock = 0;
    this.nextBlink = 3 + Math.random()*3;
    this.blinkAt = this.surprisedAt = this.shakeAt = -10;
    this.jitter = vec();
    this.nextJitter = 0;
    this.point = this.reach = this.release = this.held = null;
  }

  morph(name,value) {
    this.face.morphTargetInfluences[this.face.morphTargetDictionary[name]]=value;
  }

  lookAt(point3, eyeContact) {
    this.point = point3; // live world position, including camera orbit or a moving toy
    this.eyeContact = eyeContact;
  }

  blink() { this.blinkAt = this.clock; }
  surprise() { this.surprisedAt = this.clock; }
  shake() { this.shakeAt = this.clock; }
  hold(toyMesh) {
    this.held = toyMesh;
    this.release = null;
  }

  drop() {
    if (this.held) {
      this.release = {start:this.clock, hands:this.arms.map(arm => arm.hand.position.clone())};
      this.held = null;
    }
  }

  reachTo(point3, success = true, duration = .4) {
    this.reach = {start:this.clock, point:point3, success, duration, side:point3.x < 0 ? -1 : 1};
  }

  setMouth(open, round) {
    this.morph("Babble",open);
    this.morph("Round",round);
  }

  gaze(dt, surprise) {
    if (!this.point) return;
    const v = this.point.clone().sub(this.head.position);
    const yaw = Math.atan2(v.x, v.z);
    const pitch = -Math.atan2(v.y, Math.hypot(v.x,v.z));
    const turn = this.eyeContact ? .94 : .24;
    const headEase = 1 - Math.exp(-6*dt);
    this.head.rotation.order = "YXZ";
    this.head.rotation.z = .037;
    this.head.rotation.y += (yaw * turn - this.head.rotation.y) * headEase;
    this.head.rotation.x += (pitch * turn - this.head.rotation.x) * headEase;
    if (this.dominance < .4) {
      if (this.clock >= this.nextJitter) {
        this.jitter.set((Math.random()-.5)*6*rad, (Math.random()-.5)*6*rad, 0);
        this.nextJitter = this.clock + .2 + Math.random()*.2;
      }
    } else this.jitter.set(0,0,0);
    const blink = Math.sin(Math.PI * clamp((this.clock-this.blinkAt)/.17, 0, 1));
    const target = this.head.worldToLocal(this.point.clone());
    // The upper lids follow the pupils down without snapping shut when attention shifts.
    const downLook=clamp(this.head.rotation.x-.13,0,.15)/.15;
    this.morph("Blink",blink + (1-blink)*downLook*.36);
    this.morph("Binding",surprise);
    for (const eye of this.eyes) {
      const local = target.clone().sub(eye.position);
      const x = -Math.atan2(local.y, Math.hypot(local.x,local.z)) + this.jitter.x;
      const y = Math.atan2(local.x,Math.max(.215,local.z)) + this.jitter.y;
      const fast = 1 - Math.exp(-19*dt);
      eye.rotation.order = "YXZ";
      eye.rotation.x += (clamp(x,-13*rad,6*rad)-eye.rotation.x)*fast;
      eye.rotation.y += (clamp(y,-9.5*rad,9.5*rad)-eye.rotation.y)*fast;
    }
  }

  idle(dt) {
    this.clock += dt;
    if (this.clock >= this.nextBlink) {
      this.blink();
      this.nextBlink = this.clock + 2 + Math.random()*4;
    }
    const surprise = Math.sin(Math.PI*clamp((this.clock-this.surprisedAt)/.6, 0, 1));
    this.gaze(dt, surprise);
    this.torso.position.y = Math.sin(this.clock * 2.6) * .0013;
    const wave = Math.sin(6*Math.PI*clamp((this.clock-this.shakeAt)/.5, 0, 1));
    if (this.held) {
      this.held.position.y += wave*.018;
      this.held.rotation.z = wave*.15;
    }
    const reach = this.reach;
    for (const arm of this.arms) {
      const goal = rest(arm.side);
      let grip = 0;
      if (this.release) {
        const amount = ease((this.clock-this.release.start)/.31);
        const from = this.release.hands[arm.side<0 ? 0 : 1];
        goal.lerp(from,1-amount);
        if (amount===1) this.release = null;
      }
      if (this.held) {
        const center = this.held.position;
        const {radius,shape}=this.held.userData;
        const contact = center.clone().add(vec(arm.side*(radius+.025),
          shape==="duck" ? -.012 : .004,.016));
        grip = 1 - ease((center.distanceTo(arm.joint)-.235)/.090);
        goal.lerp(contact, grip);
      }
      if (reach && arm.side === reach.side) {
        const t = (this.clock-reach.start)/reach.duration;
        const amount = (t <= 1 ? ease(t) : 1-ease(t-1)) * (reach.success ? 1 : .68);
        if (t<=1 || !this.held) goal.lerp(reach.point, amount);
        if (t>=2) this.reach = null;
      }
      poseArm(arm, goal, grip);
    }
  }
}
