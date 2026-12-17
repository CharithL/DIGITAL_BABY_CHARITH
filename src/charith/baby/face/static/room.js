import * as T from "three";
import {group, mesh, oval, box, line, material, shadow} from "./meshes.js";

const colours = {red:0xe94436, blue:0x3d94df, yellow:0xffbd16, green:0x58b780, brown:0xb26c42};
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
  g.rotation.y=.65;
}

function crate(g, mat) {
  box(g,mat,0,-.037,0,.124,.009,.109);
  for (const s of [-1,1]) {
    box(g,mat,s*.058,0,0,.011,.081,.109);
    box(g,mat,0,0,s*.050,.107,.081,.011);
    box(g,0xd99860,s*.058,.038,0,.014,.009,.111);
    box(g,0xd99860,0,.038,s*.050,.118,.009,.014);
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
      for (const sign of [-1,1]) rim(g,0xff9d75,sign*.015,.042,.0016);
      g.rotation.z = -.36;
  }
  root.userData = {...data, radius:radius*scale};
  const width = data.shape === "box" ? .25 : .15;
  root.contact = shadow(scene,0,.001,0,width,width*.8);
  return root;
}

function star(parent, x, y, z, color, size) {
  const shape = new T.Shape();
  for (let i=0;i<10;i++) {
    const r = size*(i%2 ? .53 : 1), a=i*Math.PI/5;
    const p = [r*Math.sin(a),r*Math.cos(a)];
    if (i) shape.lineTo(...p);
    else shape.moveTo(...p);
  }
  shape.closePath();
  return mesh(parent,new T.ExtrudeGeometry(shape,{depth:.004, bevelSize:.004,bevelThickness:.004,
    bevelSegments:5}),color,x,y,z);
}

// Quiet, non-interactive scenery is behind the edge of the simulation grid.
function backdrop(scene) {
  box(scene,0xffe4c7,0,.5,-.58,3,1.3,.04);
  box(scene,0xfff2d9,0,.035,-.54,3,.085,.035);
  box(scene,0xe7be93,0,-.036,0,4,.038,3);
  for (let i=-5;i<=5;i++) {
    box(scene,0xdbaf86,i*.22,-.017,0,.002,.001,2);
  }
  // Window and gently pleated curtains.
  const window = group(scene,-.69,.38,-.5);
  box(window,new T.MeshBasicMaterial({color:0xfff9df}),0,0,0,.59,.51,.036);
  for (const x of [-.29,0,.29]) box(window,cream,x,0,.024,.024,.52,.034);
  box(window,cream,0,0,.024,.58,.019,.034);
  box(window,cream,0,-.25,.03,.65,.034,.105);
  for (let i=0;i<5;i++) {
    oval(window,i%2 ? 0xf8c38c : 0xf7cb9f,.27+i*.023,.09,.075,.024,.43,.025);
  }
  const picture = group(scene,.485,.343,-.52);
  picture.rotation.z = -.045;
  box(picture,0xc2895a,0,0,0,.301,.308,.035,.013);
  box(picture,0xfff2d9,0,0,.019,.275,.282,.009);
  for (const [i,c] of [0xd87a55,0xf2b752,0x8eb8a4].entries()) {
    mesh(picture,new T.TorusGeometry(.096-i*.024,.009,12,40,Math.PI), c,0,-.042,.028);
  }
  for (const side of [-1,1]) {
    oval(picture,0xfff8ed,side*.072,-.052,.034,.041,.019,.011);
    oval(picture,0xfff8ed,side*.081,-.037,.034,.022,.021,.011);
  }
  for (const [x,y,s,c] of [[-.218,.359,.044,0xf6b645],[.214,.414,.037,0xe89060],[.262,.265,.023,0xe9b550]]) {
    line(scene,0xe1bda0,.0016,[[x,.68,-.42],[x,y,-.42]]);
    star(scene,x,y,-.418,c,s).rotation.z = x;
  }
  // Low wooden ledge and a pastel stacking toy, outside the play mat.
  box(scene,0xe1ae7d,.68,.043,-.35,.69,.121,.24,.018);
  for (let i=0;i<4;i++) {
    const color = [0x90c1b4,0xf3a780,0xffcc66,0xcc8978][i];
    oval(scene,color,.534,.12+i*.035,-.34,.085-i*.014,.023,.085-i*.014);
  }
  oval(scene,cream,.534,.26,-.34,.029);
  shadow(scene,.534,.104,-.34,.245,.19);
  shadow(scene,.63,-.016,-.35,.9,.33);
}

export function room(scene, world, cell) {
  scene.background = new T.Color(0xffead1);
  const ambient = new T.HemisphereLight(0xfffafd,0xffe0df,2.04);
  const key = new T.DirectionalLight(0xfff6e8,1.68);
  key.position.set(-.52,1,.55);
  key.castShadow = true;
  Object.assign(key.shadow.camera,{left:-.65,right:.65,top:.65,bottom:-.65,near:.1,far:2.7});
  key.shadow.mapSize.set(768,768);
  key.shadow.normalBias = .001;
  key.shadow.bias = -.00025;
  key.shadow.radius = 3.5;
  scene.add(key,ambient);
  const background = group(scene);
  backdrop(background);
  background.traverse(o => { o.castShadow = false; o.receiveShadow = false; });
  const w = world.width*cell, d = world.height*cell;
  const mat = group(scene,((world.width-1)/2-world.seat[0])*cell,0,
                    (world.seat[1]-(world.height-1)/2)*cell);
  box(mat,0x75aaa3,0,-.015,0,w+.049,.028,d+.049,.014);
  box(mat,0xbde0ce,0,-.009,0,w+.024,.018,d+.024,.009);
  const edge = material(0x9ecabf);
  for (let x=1;x<world.width;x++) {
    box(mat,edge,x*cell-w/2,0,0,.0018,.0005,d+.014);
  }
  for (let y=1;y<world.height;y++) {
    box(mat,edge,0,0,y*cell-d/2,w+.014,.0005,.0018);
  }
  shadow(scene,0,.001,0,.49,.32);
}
