import * as T from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";

export const vec = (x, y, z) => new T.Vector3(x, y, z);
export const clamp = T.MathUtils.clamp;
export const ease = x => (x = clamp(x, 0, 1), x * x * (3 - 2 * x));
export const material = (color, roughness = .8) => new T.MeshStandardMaterial({color, roughness});

export function group(parent, x = 0, y = 0, z = 0) {
  const g = new T.Group();
  parent.add(g);
  g.position.set(x, y, z);
  return g;
}

export function mesh(parent, geometry, surface, x = 0, y = 0, z = 0) {
  const obj = new T.Mesh(geometry, surface.isMaterial ? surface : material(surface));
  obj.position.set(x, y, z);
  obj.castShadow = true;
  obj.receiveShadow = true;
  parent.add(obj);
  return obj;
}

const sphere = new T.SphereGeometry(1, 32, 24);
export function oval(parent, surface, x, y, z, rx, ry = rx, rz = rx) {
  const obj = mesh(parent, sphere, surface, x, y, z);
  obj.scale.set(rx, ry, rz);
  return obj;
}

export function box(parent, surface, x, y, z, w, h, d, radius = .004) {
  return mesh(parent, new RoundedBoxGeometry(w, h, d, 3, radius), surface, x, y, z);
}

export function line(parent, surface, radius, points) {
  const curve = new T.CatmullRomCurve3(points.map(p => vec(...p)));
  return mesh(parent, new T.TubeGeometry(curve, 24, radius, 8), surface);
}

// Feathered contact shadows supplement the directional shadow on the mat.
const gradient = document.createElement("canvas");
gradient.width = gradient.height = 128;
const ctx = gradient.getContext("2d");
const shade = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
shade.addColorStop(0, "white");
shade.addColorStop(.5, "rgba(255,255,255,.45)");
shade.addColorStop(1, "transparent");
ctx.fillStyle = shade;
ctx.fillRect(0, 0, 128, 128);
const blur = new T.CanvasTexture(gradient);

export function shadow(parent, x, y, z, width, depth, opacity = .36) {
  const mat = new T.MeshBasicMaterial({color:0x57362a, map:blur, transparent:true, opacity, depthWrite:false});
  const obj = mesh(parent, new T.PlaneGeometry(width, depth), mat, x, y, z);
  obj.castShadow = false;
  obj.rotation.x = -Math.PI / 2;
  return obj;
}
