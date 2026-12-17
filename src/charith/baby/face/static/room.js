import * as T from "three";
import {group, mesh, oval, box, line, material, shadow} from "./meshes.js";

const colours = {red:0xba1e33, blue:0x658fa8, yellow:0xffc736, green:0x98a264, brown:0xd19b63};
const cream = 0xffedc9;

function rim(parent, surface, y, radius, thickness) {
  const ring = mesh(parent, new T.TorusGeometry(radius, thickness, 10, 48), surface, 0,y,0);
  ring.rotation.x = Math.PI/2;
}

function cup(g, mat) {
  mat.side = T.DoubleSide;
  mesh(g, new T.CylinderGeometry(.038,.03,.073,48,1,true), mat);
  mesh(g, new T.CylinderGeometry(.031,.03,.006,48), mat,0,-.034,0);
  rim(g, mat,.036,.038,.003);
  const inner = material(mat.color.clone().multiplyScalar(.58));
  inner.side = T.BackSide;
  mesh(g, new T.CylinderGeometry(.035,.026,.069,48,1,true),inner);
  mesh(g, new T.TorusGeometry(.020,.005,12,32),mat,.036,0,0);
}

function duck(g, mat) {
  oval(g,mat,0,-.018,0,.041,.026,.032);
  oval(g,mat,-.015,.013,.004,.029);
  oval(g,mat,.03,-.01,0,.016,.025,.02).rotation.z = -.7;
  const bill = mesh(g,new T.ConeGeometry(.015,.03,16),0xf3742d,-.046,.007,.006);
  bill.rotation.z = Math.PI/2;
  bill.scale.x = .56;
  for (const side of [-1,1]) {
    oval(g,0x352521,-.032,.019,side*.020+.004,.0045);
    oval(g,0xffffff,-.033,.021,side*.023+.004,.0015);
    oval(g,0xffa40e,.009,-.014,side*.027,.022,.013,.008).rotation.z=.25;
  }
  g.rotation.y=2.55;
}

function crate(g, mat) {
  box(g,mat,0,-.037,0,.124,.009,.109);
  for (const s of [-1,1]) {
    box(g,mat,s*.058,0,0,.011,.081,.109);
    box(g,mat,0,0,s*.050,.107,.081,.011);
    box(g,0xdeb27f,s*.058,.038,0,.014,.009,.111);
    box(g,0xdeb27f,0,.038,s*.050,.118,.009,.014);
    box(g,0x76462d,0,.016,s*.056,.045,.011,.003,.005);
  }
}

export function toy(scene, data) {
  const root = group(scene);
  const g = group(root);
  const mat = material(colours[data.colour] ?? data.colour,.56);
  const big = data.size >= 3;
  const scale = data.shape === "box" ? (big ? 1.12 : .7) : (big ? 1.45 : 1);
  g.scale.setScalar(scale);
  let radius = .04;
  switch (data.shape) {
    case "cylinder": cup(g,mat); break;
    case "duck": duck(g,mat); radius=.043; break;
    case "cube":
      box(g,mat,0,0,0,.074,.074,.074,.009);
      g.rotation.y = data.id.endsWith("1") ? -.23 : .16;
      radius = .037;
      break;
    case "box": crate(g,mat); radius=.042; break;
    default:
      oval(g,mat,0,0,0,.045);
      radius = .045;
      for (const sign of [-1,1]) rim(g,0xffedda,sign*.015,.042,.0027);
      g.rotation.z = -.36;
  }
  root.userData = {...data, radius:radius*scale};
  const width = data.shape === "box" ? .25 : .15;
  root.contact = shadow(scene,0,.001,0,width,width*.8);
  return root;
}


export function room(scene,model) {
  scene.background=new T.Color(0xe7d9bf);
  scene.add(model);
  const fill=new T.HemisphereLight(0xfffcfa,0xfff0e2,2.03);
  const light=new T.DirectionalLight(0xfff4e8,1.73);
  light.position.set(-.59,.91,.51);
  light.castShadow=true;
  Object.assign(light.shadow.camera,{left:-.57,right:.57,top:.61,bottom:-.45,near:.01,far:2.28});
  light.shadow.mapSize.set(1024,1024);
  light.shadow.normalBias=.0009;
  light.shadow.bias=-.00024;
  light.shadow.radius=3.7;
  scene.add(fill,light);
  model.traverse(obj=>{
    if (!obj.isMesh) return;
    const room = obj.name==="Wall_and_furniture" || obj.name==="Quilt_and_oak";
    obj.castShadow=!room;
    obj.receiveShadow=obj.name==="Quilt_and_oak";
    const m=obj.material;
    if (m.map && !m.userData.balanced) {
      m.userData.balanced=true;
      m.map.anisotropy=4;
      m.emissiveMap=m.map;
      m.emissive.setScalar(room ? .72 : .63);
      m.color.setScalar(room ? .264 : .355);
    }
  });
  shadow(scene,0,.0038,.085,.51,.465,.58);
  for(const side of [-1,1]) {
    shadow(scene,.11*side,.004,.121,.168,.163,.48);
    shadow(scene,.046*side,.004,.187,.12,.174,.55);
  }
}
