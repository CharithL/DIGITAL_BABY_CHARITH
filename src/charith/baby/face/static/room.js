import * as T from "three";
import {group, mesh, oval, box, material, shadow} from "./meshes.js";

const colours = {red:0xba1e33, blue:0x658fa8, yellow:0xffc736, green:0x98a264, brown:0xd19b63};
// Generated fine grain, shared by the wooden toys. The streaks run along the boards.
function grain() {
  const data=new Uint8Array(256*256*4);
  for (let y=0;y<256;y++) for(let x=0;x<256;x++) {
    const offset=4*(x+y*256);
    const k=y*.86+3*Math.sin(x*.025+y*.017)+.7*Math.cos(x*.05-y*.1);
    const value=228+10*Math.sin(k)+7*Math.cos(k*2.7)+5*Math.sin(4.51*k+x*.67);
    data.set([value,value,value,255],offset);
  }
  const texture=new T.DataTexture(data,256,256);
  texture.generateMipmaps=true;
  texture.magFilter=T.LinearFilter;
  texture.minFilter=T.LinearMipMapLinearFilter;
  texture.needsUpdate=true;
  return texture;
}
const oak=grain();

function rim(parent, surface, y, radius, thickness) {
  const ring = mesh(parent, new T.TorusGeometry(radius, thickness, 10, 48), surface, 0,y,0);
  ring.rotation.x = Math.PI/2;
}

function cup(g, mat) {
  mat.side = T.FrontSide;
  mesh(g, new T.CylinderGeometry(.038,.03,.073,48,1,true), mat);
  mesh(g, new T.CylinderGeometry(.031,.03,.006,48), mat,0,-.034,0);
  rim(g, mat,.036,.038,.003);
  const inner = material(mat.color.clone().multiplyScalar(.41));
  inner.side = T.BackSide;
  mesh(g, new T.CylinderGeometry(.035,.026,.069,48,1,true),inner);
  mesh(g, new T.TorusGeometry(.020,.005,12,32),mat,.036,0,0);
  rim(g,mat,-.035,.029,.002);
  g.rotation.y=.29;
}

function duck(g, mat) {
  oval(g,mat,0,-.018,0,.041,.026,.032);
  oval(g,mat,-.015,.018,.004,.029,.030,.029);
  oval(g,mat,.03,-.01,0,.016,.025,.02).rotation.z = -.7;
  oval(g,0xed7228,-.045,.010,.005,.016,.005,.017).rotation.z=.06;
  oval(g,0xfa8e24,-.044,.014,.005,.018,.005,.017).rotation.z=-.08;
  for (const side of [-1,1]) {
    oval(g,0x352521,-.032,.023,side*.020+.004,.0045);
    oval(g,0xffffff,-.033,.025,side*.023+.004,.0015);
    oval(g,0xffb00e,.009,-.014,side*.027,.022,.013,.008).rotation.z=.25;
  }
  g.rotation.y=2.15;
}

function crate(g, mat) {
  g.rotation.y=-.15;
  box(g,mat,0,-.037,0,.124,.009,.109);
  for (const s of [-1,1]) {
    box(g,mat,s*.058,0,0,.011,.081,.109);
    box(g,mat,0,0,s*.050,.107,.081,.011);
    box(g,0xdeb27f,s*.058,.038,0,.014,.009,.111);
    box(g,0xdeb27f,0,.038,s*.050,.118,.009,.014);
    box(g,0x794828,0,.022,s*.056,.044,.009,.003,.004);
  }
  const star=new T.Shape();
  for (let i=0;i<10;i++) {
    const r=i%2 ? .007:.015;
    const a=i*Math.PI/5;
    star[i ? "lineTo":"moveTo"](Math.sin(a)*r,Math.cos(a)*r);
  }
  mesh(g,new T.ShapeGeometry(star),0xf6dfbb,0,-.009,.056);
}

export function toy(scene, data) {
  const root = group(scene);
  const g = group(root);
  const mat = material(colours[data.colour] ?? data.colour,.44);
  if (data.shape==="box" || data.shape==="cube") {
    mat.map=oak;
    mat.roughness=.68;
  }
  const big = data.size >= 3;
  const scale = data.shape === "box" ? (big ? 1.05 : .7) : (big ? 1.45 : .94);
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
      const band = mesh(g,new T.SphereGeometry(.04512,48,6,0,2*Math.PI,
        Math.PI/2-.105,.21),0xffe4be);
      band.material.roughness=.47;
      for (const sign of [-1,1]) rim(g,0xffdeb2,sign*.008,.0443,.0006);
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
  const fill=new T.HemisphereLight(0xfffcfa,0xffe4cc,1.42);
  const light=new T.DirectionalLight(0xfff8ed,2.07);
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
    obj.receiveShadow=!room || obj.name==="Quilt_and_oak";
    const m=obj.material;
    if (m.map && !m.userData.balanced) {
      m.userData.balanced=true;
      m.map.anisotropy=4;
      m.emissiveMap=m.map;
      m.emissive.setScalar(room ? .72 : .675);
      m.color.setScalar(room ? .273 : .348);
    }
  });
  shadow(scene,0,.0038,.109,.61,.465,.68);
  for(const side of [-1,1]) {
    shadow(scene,.11*side,.004,.121,.21,.174,.63);
    shadow(scene,.046*side,.004,.187,.15,.19,.7);
  }
}
