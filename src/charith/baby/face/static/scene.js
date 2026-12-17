import * as T from "three";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
import {Baby} from "./baby.js";
import {room, toy} from "./room.js";
import {vec, ease, clamp, mesh, group} from "./meshes.js";

// Wrap the nearest cells around the child's legs, keeping the front row on the mat.
function matPoint(place, seat, height) {
  const [x,y] = [place[0]-seat[0], seat[1]-place[1]];
  const lane = Math.abs(x);
  const z = lane === 0 ? .306 + y*.019 :
            lane === 1 ? .226 + y*.039 : .104 + y*.074;
  return vec(x*[0,.119,.231,.337][Math.min(3,lane)]/Math.max(lane,1),height,z);
}
const carry = vec(0,.148,.18);

export function syllables(text, inventory) {
  const units = [...inventory].filter(Boolean).sort((a,b) => b.length-a.length);
  const result = [];
  while (text) {
    const next = units.find(s => text.startsWith(s));
    if (!next) return [];
    result.push(next);
    text = text.slice(next.length);
  }
  return result;
}

function lips(baby, sounds, elapsed) {
  const t = elapsed / .18;
  const s = sounds[Math.floor(t)];
  if (!s) return baby.setMouth(0,0);
  const phase = t%1;
  const consonant = /^[bm]/.test(s) ? 0 : .5;
  const [open,round] = s.endsWith("oo") ? [.4,.9] : s.endsWith("uh") ? [.5,.3] : [.8,.1];
  const attack = /^[bmdg]/.test(s) ? ease((phase-.16)/.24) : 1;
  const release = 1-ease((phase-.76)/.24);
  baby.setMouth((consonant+(open-consonant)*attack)*release, round*attack*release);
}

// Calculate destinations from a complete snapshot, including nested supports.
function positions(snapshot, seat, toys) {
  const items = new Map(snapshot.map(o => [o.id,o]));
  const poses = new Map();
  const shared = new Map();
  for (const o of snapshot) {
    if (o.inside || o.on || o.held) continue;
    const k = o.place.join();
    if (!shared.has(k)) shared.set(k,[]);
    shared.get(k).push(o.id);
  }
  function position(o) {
    if (poses.has(o.id)) return poses.get(o.id);
    const radius = toys.get(o.id).userData.radius;
    let dest;
    if (o.held) dest = carry.clone();
    else if (o.inside || o.on) {
      const parent = items.get(o.inside || o.on);
      dest = position(parent).clone();
      if (o.on) dest.y += radius + toys.get(parent.id).userData.radius;
    } else {
      dest = matPoint(o.place,seat,radius);
      // Fan out co-located objects within the same cell so they remain selectable.
      const ids = shared.get(o.place.join());
      if (ids.length > 1) {
        const i = ids.indexOf(o.id);
        const count = Math.min(3,ids.length);
        dest.x += .098 * (i%count - (count-1)/2);
        dest.x = clamp(dest.x,-.335,.335);
        dest.z += i>=3 ? .075 : 0;
      }
    }
    poses.set(o.id,dest);
    return dest;
  }
  for (const item of snapshot) position(item);
  return poses;
}

function indicators(scene) {
  const ring = mesh(scene,new T.RingGeometry(.05,.053,64),
    new T.MeshBasicMaterial({transparent:true,opacity:.9,depthWrite:false,color:0xffffff}));
  ring.rotation.x = -Math.PI/2;
  const pointer = group(scene);
  const mat = new T.MeshBasicMaterial({transparent:true,opacity:.85,color:0xee663e});
  mesh(pointer,new T.CylinderGeometry(.006,.006,.035),mat,0,.024,0);
  mesh(pointer,new T.ConeGeometry(.018,.024,16),mat).rotation.z = Math.PI;
  pointer.visible = ring.visible = false;
  return {pointer,ring};
}

export class NurseryView {
  constructor(canvas, config, select, model) {
    this.config = config;
    this.scene = new T.Scene();
    this.camera = new T.PerspectiveCamera(35,1,.01,30);
    this.camera.position.set(0,.205,1.425);
    this.renderer = new T.WebGLRenderer({canvas, antialias:true, alpha:false});
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = T.PCFShadowMap;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio,1.8));
    this.controls = new OrbitControls(this.camera,canvas);
    this.controls.target.set(0,.225,.075);
    Object.assign(this.controls, {enablePan:false,enableZoom:false,minAzimuthAngle:-.105,
      maxAzimuthAngle:.105,minPolarAngle:1.515,maxPolarAngle:1.635,enableDamping:true});
    this.controls.update();
    this.controls.saveState();
    const resize = () => {
      const w = canvas.clientWidth, h = canvas.clientHeight;
      this.camera.aspect = w/h;
      this.camera.fov = 2*Math.atan(Math.max(512/2350,.310/this.camera.aspect))*180/Math.PI;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w,h,false);
      this.dirty = true;
    };
    new ResizeObserver(resize).observe(canvas);
    resize();
    room(this.scene,model);
    this.baby = new Baby(model);
    this.toys = new Map(config.objects.map(o => [o.id,toy(this.scene,o)]));
    this.mark = indicators(this.scene);
    this.motions = [];
    this.sounds = [];
    this.snapshot(config.initial);
    this.picking(canvas, select);
    this.bubble = document.getElementById("babble");
    this.clock = new T.Clock();
    // A paused nursery only needs a new frame when the caregiver moves the camera.
    this.dirty = true;
    this.controls.addEventListener("change", () => { this.dirty=true; });
    this.renderer.setAnimationLoop(() => {
      if (!this.paused || this.dirty) this.frame();
    });
  }

  picking(canvas, select) {
    let start;
    const ray = new T.Raycaster();
    const pick = e => {
      const rect = canvas.getBoundingClientRect();
      ray.setFromCamera({x:2*(e.clientX-rect.left)/rect.width-1,
                         y:1-2*(e.clientY-rect.top)/rect.height},this.camera);
      const roots = [...this.toys.values(),this.baby.root].filter(o => o.visible);
      const hit = ray.intersectObjects(roots,true)[0];
      if (!hit) return;
      let obj = hit.object;
      while (obj && !obj.userData.id) obj = obj.parent;
      return obj?.userData.id;
    };
    canvas.addEventListener("pointerdown", e => { start = [e.clientX,e.clientY]; });
    canvas.addEventListener("pointermove", e => {
      if (!e.buttons) canvas.style.cursor = pick(e) ? "pointer" : "grab";
    });
    canvas.addEventListener("click", e => {
      if (!start || Math.hypot(e.clientX-start[0],e.clientY-start[1]) > 5) return;
      const id = pick(e);
      if (id) select(id);
    });
  }

  snapshot(world) {
    const poses = positions(world,this.config.world.seat,this.toys);
    this.baby.held = null;
    for (const item of world) {
      const toy = this.toys.get(item.id);
      toy.position.copy(poses.get(item.id));
      toy.visible = item.visible;
      if (item.held) this.baby.hold(toy);
    }
  }

  turn(rec, current = false) {
    const {infant,world,events,measures} = rec;
    const baby = this.baby;
    this.started = baby.clock;
    this.sounds = current ? [] : syllables(infant.vocalisation || "",this.config.syllables);
    this.bubble.textContent = this.sounds.join("");
    this.bubble.hidden = !this.sounds.length;
    baby.dominance = infant.dominance;
    const contact = infant.gaze === "face";
    baby.lookAt(contact ? this.camera.position : this.toys.get(infant.gaze).position, contact);
    this.attended = this.toys.get(rec.caregiver.attending_to);
    this.joint = measures.joint_attention;
    this.pointed = current ? null : this.toys.get(events.caregiver.find(e => e.atom === "POINT")?.obj);
    this.motions = [];
    baby.reach = null;
    if (current) {
      this.snapshot(world);
      return;
    }
    if (rec.mind?.new_binding) baby.surprise();
    const effect = events.infant[0];
    const target = this.toys.get(infant.action_target);
    const unit = Math.min(.4,this.config.turn_seconds*.44);
    if (target && (infant.action === "reach" || effect?.atom === "MOVE")) {
      const contact = target.position.clone();
      contact.z -= target.userData.radius*.54;
      baby.reachTo(contact,["GRASP","MOVE"].includes(effect?.atom),unit);
    }
    if (effect?.atom === "SHAKE") baby.shake();
    const final = positions(world,this.config.world.seat,this.toys);
    for (const item of world) {
      const obj = this.toys.get(item.id);
      obj.rotation.z = 0;
      const action = effect?.obj === item.id ? effect : null;
      const parentMoved = events.caregiver.some(e => e.obj === item.id && e.atom !== "POINT");
      const delay = ["GRASP","MOVE"].includes(action?.atom) ? unit : 0;
      const release = action?.atom === "RELEASE" || action?.atom === "CONTAIN";
      const first = obj.position.clone();
      const dest = final.get(item.id);
      const motion = {obj, first, dest, delay, duration:unit, visible:item.visible,
        held:item.held, lift:item.inside || item.on ? .09 : 0, release};
      // Preserve the intermediate infant action when the parent moves that same toy.
      if (action && parentMoved) {
        const seat = this.config.world.seat;
        if (action.atom === "GRASP") motion.via = carry;
        else if (action.to) motion.via = matPoint(action.to,seat,obj.userData.radius);
        else if (action.in) motion.via = this.toys.get(action.in).position.clone();
        else if (action.atom === "SHAKE") motion.delay = .5;
        if (motion.via) motion.duration *= .58;
      }
      if (item.visible) obj.visible = true;
      if (!item.held && baby.held === obj && !motion.delay) baby.drop();
      this.motions.push(motion);
    }
  }

  animateToys(elapsed) {
    const baby = this.baby;
    for (const m of this.motions) {
      const t = (elapsed-m.delay)/m.duration;
      const dest = m.via && t<1 ? m.via : m.dest;
      const from = m.via && t>=1 ? m.via : m.first;
      const progress = clamp(m.via && t>=1 ? t-1 : t,0,1);
      const obj = m.obj;
      obj.position.lerpVectors(from,dest,ease(progress));
      if (m.release && !m.lift && t<1) {
        obj.position.y = from.y+(dest.y-from.y)*progress**2;
      } else if (!from.equals(dest)) obj.position.y += m.lift*Math.sin(Math.PI*progress);
      if (t>=0 && (dest === carry || (m.held && dest === m.dest))) baby.hold(obj);
      else if (t>=0 && baby.held === obj) baby.drop();
      if (progress>=1 && dest === m.dest) obj.visible = m.visible;
    }
    for (const obj of this.toys.values()) {
      const height = obj.position.y - obj.userData.radius;
      obj.contact.position.set(obj.position.x,.004,obj.position.z);
      obj.contact.visible = obj.visible;
      obj.contact.material.opacity = .83 * clamp(1-height*9,.16,1);
      obj.traverse(child => {
        if (child.material?.emissive) {
          child.material.emissive.setHex(this.joint && obj===this.attended ? 0x130900 : 0);
        }
      });
    }
  }

  frame() {
    const dt = this.clock.getDelta();
    this.dirty = false;
    this.controls.update();
    if (!this.paused) {
      const elapsed = this.baby.clock - (this.started ?? 0);
      this.animateToys(elapsed);
      this.baby.idle(Math.min(dt,.5));
      lips(this.baby,this.sounds,elapsed);
      if (elapsed > .95) this.bubble.hidden = true;
      const {ring,pointer} = this.mark;
      ring.visible = !!this.attended?.visible;
      if (ring.visible) {
        ring.position.copy(this.attended.position);
        ring.position.y -= this.attended.userData.radius - .004;
        ring.scale.setScalar(this.attended.userData.shape==="box" ? 1.65 : 1);
        ring.material.color.setHex(this.joint ? 0xffe462 : 0xffffff);
      }
      pointer.visible = !!this.pointed?.visible && elapsed < 1;
      if (pointer.visible) {
        pointer.position.copy(this.pointed.position);
        pointer.position.y += this.pointed.userData.radius+.033;
      }
    }
    if (!this.bubble.hidden) {
      const p = vec(.144,.33,.02).project(this.camera);
      this.bubble.style.left = Math.min(81,(p.x+1)*50)+"%";
      this.bubble.style.top = (1-p.y)*50+"%";
    }
    this.renderer.render(this.scene,this.camera);
  }
}
