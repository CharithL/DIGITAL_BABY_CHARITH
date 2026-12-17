import * as T from "three";
import {vec, group, mesh, oval, line, material, clamp, ease} from "./meshes.js";

const skin = material(0xf5b18c), hair = material(0x482621), shirt = material(0xfff2ce);
const peach = material(0xe97349), lip = material(0xc86a5c);
const up = vec(0, 1, 0), rad = Math.PI / 180;
const rest = side => vec(side * .171, .039, .043);

// A broad cranium, a little extra volume around the cheeks, and a soft blush.
function cranium(parent) {
  const geo = new T.SphereGeometry(1, 96, 72);
  const pos = geo.attributes.position;
  const colors = [];
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const cheek = Math.exp(-(((Math.abs(x) - .54) / .26) ** 2 + ((y + .31) / .17) ** 2));
    const weight = z > 0 ? cheek : 0;
    const chin = z > 0 ? Math.exp(-((x/.28)**2 + ((y+.74)/.16)**2)) : 0;
    const socket = z > 0 ? Math.exp(-(((Math.abs(x)-.36)/.18)**2 + ((y+.068)/.13)**2)) : 0;
    pos.setXYZ(i, x * (.121 + .005 * weight), y * .127,
      z * .115 + weight * .006 + .004 * chin - .004 * socket);
    colors.push(...skin.color.clone().lerp(new T.Color(0xf0616a), weight * .63).toArray());
  }
  geo.setAttribute("color", new T.Float32BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  const mat = material(0xffffff);
  mat.vertexColors = true;
  mesh(parent, geo, mat);
}

function makeEye(head, side) {
  const mount = group(head, side * .045, -.009, .0935);
  const eye = group(mount);
  oval(eye, 0xfff9ee, 0, 0, 0, .0195);
  oval(eye, material(0x341f1c, .36), 0, 0, .0129, .015, .0156, .0075);
  oval(eye, 0x6b3a24, 0, -.001, .0153, .0127, .013, .0055);
  oval(eye, material(0x21181b, .25), 0, .001, .0178, .0099, .0105, .004);
  const glint = new T.MeshBasicMaterial({color:0xffffff});
  oval(eye, glint, -.0046, .006, .0212, .0034);
  oval(eye, glint, .005, -.0038, .021, .0015);
  const lid = mesh(mount, new T.SphereGeometry(.0226, 36, 22, 0, 2*Math.PI, 0, Math.PI/2), skin);
  const brow = group(head, side * .045, .021, .104);
  line(brow, 0x82503b, .002, [[-.013*side,0,.005], [0,.003,0], [.013*side,.0003,-.006]]);
  return {mount, eye, lid, brow};
}

function makeHead(root) {
  const head = group(root, 0, .301, -.018);
  cranium(head);
  for (const s of [-1, 1]) {
    oval(head, skin, s*.117, -.018, 0, .021, .029, .016);
    oval(head, 0xe28c71, s*.124, -.018, .012, .0105, .017, .0058);
    oval(head, skin, s*.118, -.026, .014, .007, .010, .004);

  }
  oval(head, skin, 0, -.033, .108, .014, .010, .012);

  // Short swept locks, kept above the forehead.
  const tuft = group(head, 0, .114, .036);
  for (const side of [-1, 1]) {
    const lock = oval(tuft, hair, side*.036, -.01, .006, .036, .016, .027);
    lock.rotation.z = -side*.44;
    lock.rotation.x = -.25;
  }
  oval(tuft, hair, 0, .004, .005, .047, .023, .032);
  const curl = group(tuft, -.005,.003,.017);
  line(curl, hair, .011, [[-.029,.002,.012],[-.014,.021,0],[.013,.031,0],
                            [.027,.021,.003],[.026,.015,.004]]);
  oval(curl, hair, .026,.015,.004,.011);
  oval(tuft, hair, -.013,-.008,.024,.036,.013,.019).rotation.z = .44;
  return head;
}

function body(root) {
  const torso = group(root, 0, .112, -.022);
  mesh(torso, new T.CapsuleGeometry(.085, .056, 12, 32), shirt).scale.z = .82;
  oval(torso, peach, 0, -.034, .003, .098, .091, .082);
  oval(torso, peach, 0, -.008, .051, .073,.056,.036);
  for (const s of [-1, 1]) {
    line(torso, peach, .013, [[s*.047,.07,.027],[s*.048,.043,.058],[s*.045,.006,.070]]);
    oval(torso, 0xffc659, s*.044, .017, .082, .008,.008,.004);
    oval(torso, peach, s*.086, -.069, .028, .068,.050,.065);
    oval(torso, shirt, s*.108, -.077, .066, .037,.041,.04);
  }
  oval(torso, shirt, 0, -.015, .088, .012,.012,.002);
  for (let i=0; i<8; i++) {
    const a = i * Math.PI / 4;
    oval(torso, shirt, .018*Math.sin(a), -.015+.018*Math.cos(a), .086, .002,.003,.002).rotation.z = -a;
  }
  return torso;
}

function makeArm(root, side) {
  const joint = vec(side*.083, .155, -.003);
  const hand = group(root);
  oval(hand, skin, 0, 0, 0, .029,.024,.027);
  const thumb = oval(hand, skin, -side*.021, .008,.01, .012,.013,.015);
  const upper = mesh(root, new T.CapsuleGeometry(.027, .06, 8, 24), shirt);
  const forearm = mesh(root, new T.CapsuleGeometry(.022, .066, 8, 24), skin);
  return {joint, hand, thumb, upper, forearm, side};
}

function bone(mesh, from, to, length) {
  const axis = to.clone().sub(from);
  mesh.position.lerpVectors(from, to, .5);
  mesh.scale.y = (axis.length() + .024) / length;
  mesh.quaternion.setFromUnitVectors(up, axis.normalize());
}

// Equal-length links. Project the outward elbow hint onto the bend plane.
function poseArm(arm, goal, grip) {
  const {joint, side, hand, thumb, upper, forearm} = arm;
  const direction = goal.clone().sub(joint);
  const distance = clamp(direction.length(), .001, .205);
  direction.normalize();
  hand.position.copy(joint).addScaledVector(direction, distance);
  thumb.position.x = -side * (.027 - grip*.009);
  hand.rotation.z = side * grip * .48;
  const bend = vec(side, -.7, -.45).projectOnPlane(direction).normalize();
  const elbow = joint.clone().lerp(hand.position,.5)
    .addScaledVector(bend, Math.sqrt(.103**2 - (distance/2)**2));
  bone(upper, joint, elbow, .114);
  bone(forearm, elbow, hand.position, .110);
}

export class Baby {
  constructor(scene) {
    this.root = group(scene);
    this.root.userData.id = "baby";
    this.torso = body(this.root);
    this.head = makeHead(this.root);
    this.eyes = [-1,1].map(side => makeEye(this.head, side));
    this.arms = [-1,1].map(side => makeArm(this.root, side));
    this.mouth = group(this.head, 0, -.06, .102);
    this.mouth.rotation.x = .48;
    this.lips = oval(this.mouth, lip, 0,0,0, .017,.005,.003);
    this.opening = oval(this.mouth, 0x662d2e, 0,0,.002, .014,.003,.002);
    this.setMouth(0, 0);
    this.clock = 0;
    this.nextBlink = 3 + Math.random()*3;
    this.blinkAt = this.surprisedAt = this.shakeAt = -10;
    this.jitter = vec();
    this.nextJitter = 0;
    this.point = null;
    this.reach = null;
    this.release = null;
    this.held = null;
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
    const width = .013 - round*.007;
    this.lips.scale.set(width+.003, .004+open*.010, .003);
    this.opening.scale.set(width, .0016+open*.010, .002);
  }

  gaze(dt, surprise) {
    if (!this.point) return;
    const v = this.point.clone().sub(this.head.position);
    const yaw = Math.atan2(v.x, v.z);
    const pitch = -Math.atan2(v.y, Math.hypot(v.x,v.z));
    const turn = this.eyeContact ? 1 : .30;
    const headEase = 1 - Math.exp(-6*dt);
    this.head.rotation.order = "YXZ";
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
    for (const {eye, mount, lid, brow} of this.eyes) {
      const local = target.clone().sub(mount.position);
      const x = -Math.atan2(local.y, Math.hypot(local.x,local.z)) + this.jitter.x;
      const y = Math.atan2(local.x, local.z) + this.jitter.y;
      const fast = 1 - Math.exp(-19*dt);
      eye.rotation.order = "YXZ";
      eye.rotation.x += (clamp(x,-25*rad,25*rad)-eye.rotation.x)*fast;
      eye.rotation.y += (clamp(y,-35*rad,35*rad)-eye.rotation.y)*fast;
      lid.rotation.x = -.60 - surprise*.47 + 2.65*blink;
      brow.position.y = .021 + .005 * surprise;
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
    this.torso.position.y = .112 + Math.sin(this.clock * 2.6) * .0018;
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
        const contact = center.clone().add(vec(arm.side*(this.held.userData.radius+.013),0,0));
        grip = 1 - ease((center.distanceTo(arm.joint)-.17)/.085);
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
