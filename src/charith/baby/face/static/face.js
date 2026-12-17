import {GLTFLoader} from "three/addons/loaders/GLTFLoader.js";
import {NurseryView} from "./scene.js";

const $ = id => document.getElementById(id);
const icons = {
  sound:"M11 4 5 9H2v6h3l6 5z M15 8q4 4 0 8 M18 5q7 7 0 14",
  mute:"M11 4 5 9H2v6h3l6 5z M16 9l6 6m0-6-6 6",
  pause:"M7 5h3v14H7z M15 5h3v14h-3z",
  play:"M7 4v16l13-8z",
  stop:"M6 5h12q1 0 1 1v12q0 1-1 1H6q-1 0-1-1V6q0-1 1-1Z",
  eye:"M2 12Q12-3 22 12 12 27 2 12Z M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  reset:"M3 11a9 9 0 1 1 2 7M3 4v7h7",
  expand:"M3 9V4h5M16 4h5v5M3 15v5h5M16 20h5v-5",
  talk:"M4 16q-2-2-2-5a10 9 0 1 1 7 8.6L3 21Z M8 11h.2M12 11h.2M16 11h.2",
  mic:"M9 5a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0Z M5 10v1a7 7 0 0 0 14 0v-1M12 18v4m-4 0h8",
  send:"M3 10 21 3l-7 18-3-8z M11 13 21 3",
  cursor:"M5 3l16 8-7 2 4 6-3 2-4-6-4 5z",
  down:"M6 9l6 6 6-6",
  point:"M9 13V4a1.8 1.8 0 0 1 3.6 0v7q1-3 3-1 2-1 3 1 3-1 3 2v2l-2 6H9l-6-8q1-3 3-1l3 3",
  give:"M2 14h3l4-3h5a2 2 0 0 1 0 4h-4m5 0 4-2c3-1 4 2 2 3l-8 5-8-3H2z M13 8Q5 2 11 2l2 1 2-1Q21 2 13 8Z",
  cup:"M4 5h14l-2 15H6z M18 7h2q4 5-3 7",
  box:"M2 7l10-5 10 5v11l-10 4-10-4ZM2 7l10 5 10-5M12 12v10M7 5l10 5",
  stack:"M2 8l10-5 10 5-10 5z M2 12l10 5 10-5M2 16l10 5 10-5",
  mind:"M12 6c0-5-7-5-7 0-3 1-4 5-2 7-2 3 0 6 3 6 1 4 6 3 6-1V6c0-5 7-5 7 0 3 1 4 5 2 7 2 3 0 6-3 6-1 4-6 3-6-1M5 6q0 3 3 3M19 6q0 3-3 3M6 19q-1-4 3-5M18 19q1-4-3-5"
};
function icon(el,name) {
  el.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="'+icons[name]+'"/></svg>';
}
document.querySelectorAll("i[data-icon]").forEach(i => icon(i,i.dataset.icon));
const element = (tag,text) => {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
};
const actionButtons = [...document.querySelectorAll("[data-action]")];
const hint = $("hint").textContent;
const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
const synth = window.speechSynthesis;
const loader = new GLTFLoader();
const model = await loader.loadAsync("/static/charith.glb", event=>{
  if (event.total) $("loading").textContent = "Loading CHARITH · "+Math.round(100*event.loaded/event.total)+"%";
}).catch(error=>{
  $("loading").textContent = "Couldn’t load the nursery. Check your connection and reload.";
  throw error;
});
const events = new EventSource("/events");
let view, config, last, mic, toastTimer, speechTimer, flashTimer;
let selected = "baby", pending = null, paused = false, finished = false, connected = false, sound;
const human = () => config?.caregiver_backend === "human";
const active = () => human() && connected && !paused && !finished;
const info = id => config.objects.find(o => o.id === id);
const state = id => last?.world.find(o => o.id === id);
function name(id) {
  if (id === "baby") return "CHARITH";
  if (id === "face") return human() ? "You" : "Caregiver";
  const data = info(id);
  if (!data) return "—";
  const s = id === data.name ? id : id.replace(/(\d+)$/, " $1");
  return s[0].toUpperCase()+s.slice(1);
}

function toast(text) {
  clearTimeout(toastTimer);
  $("message").textContent = text;
  $("message").hidden = false;
  toastTimer = setTimeout(() => $("message").hidden=true,3300);
}

async function post(msg, path="/input") {
  try {
    const result = await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(msg)});
    if (!result.ok) throw Error();
    return true;
  } catch {
    toast("Couldn’t send that to the nursery.");
    return false;
  }
}

function buttons() {
  const object = info(selected);
  $("pause").disabled = $("stop").disabled = !connected || finished;
  $("text").disabled = $("say").disabled = $("selected").disabled = $("mic").disabled = !active();
  $("mic").hidden = !human() || !Recognition;
  $("pause").querySelector("span").textContent = paused ? "Resume" : "Pause";
  icon($("pause").querySelector("i"),paused?"play":"pause");
  $("selected").value = selected;
  for (const button of actionButtons) {
    const {action,shape} = button.dataset;
    let enabled = active() && config.actions && object;
    if (action === "point") enabled &&= state(selected)?.visible !== false;
    else enabled &&= object.movable;
    if (action === "give" || action === "show") enabled &&= !state(selected)?.held;
    if (shape) enabled &&= config.objects.some(o => o.container && o.shape===shape && o.id!==selected);
    button.disabled = !enabled;
    button.classList.toggle("active",pending?.button===button);
  }
  if (!active() && mic) mic.stop();
}

function status(label) {
  $("status").textContent = label;
  $("status").classList.toggle("live",connected && !paused && !finished);
  buttons();
}

function act(type, target) {
  post({kind:"act",type,object:selected,target});
}

function select(id) {
  if (!active()) return;
  if (pending) {
    if (id!=="baby" && id!==selected && (!pending.shape || info(id)?.shape===pending.shape)) {
      act(pending.action,id);
    } else toast("Placement cancelled.");
    pending = null;
    $("hint").textContent = hint;
  } else {
    selected = id;
    post({kind:"look",target:id});
  }
  buttons();
}
$("selected").onchange = e => select(e.target.value);
for (const button of actionButtons) {
  button.onclick = () => {
    if (!active()) return;
    const {action,shape} = button.dataset;
    const targets = config.objects.filter(o => o.id!==selected && o.container && o.shape===shape);
    const cancel = pending?.button===button;
    pending = null;
    $("hint").textContent = hint;
    if (!cancel) {
      if (action === "put_on" || targets.length > 1) {
        pending = {button,action,shape};
        $("hint").textContent = "Choose "+(shape ? "a cup" : "a second toy")+" in the scene or list. Press Esc to cancel.";
      } else act(action,targets[0]?.id ?? null);
    }
    buttons();
  };
}
document.addEventListener("keydown", e => {
  if (pending && e.key==="Escape") pending.button.click();
});
$("speak").onsubmit = async e => {
  e.preventDefault();
  const text = $("text").value.trim();
  if (active() && text && await post({kind:"say",text})) {
    if ($("text").value.trim() === text) $("text").value = "";
    $("text").focus();
  }
};
$("mic").onclick = () => {
  if (mic) return mic.stop();
  const recognizer = mic = new Recognition();
  recognizer.continuous = true;
  recognizer.interimResults = false;
  recognizer.lang = "en-US";
  function listening(on) {
    $("mic").classList.toggle("listening",on);
    $("mic").querySelector("span").hidden = !on;
    $("mic").title = on ? "Stop microphone" : "Start microphone";
    $("mic").setAttribute("aria-label",$("mic").title);
  }
  recognizer.onstart = () => listening(true);
  recognizer.onend = () => { listening(false); mic=null; };
  recognizer.onerror = e => toast("Microphone: "+e.error);
  recognizer.onresult = e => {
    for (let i=e.resultIndex;i<e.results.length;i++) {
      if (active() && e.results[i].isFinal) post({kind:"say",text:e.results[i][0].transcript});
    }
  };
  recognizer.start();
};

function toggleSound(on) {
  sound = on;
  if (!sound) synth?.cancel();
  icon($("sound").querySelector("i"),sound?"sound":"mute");
  $("sound").setAttribute("aria-pressed",String(sound));
}
function speak(text, baby) {
  if (!sound || !synth || !text || paused) return;
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "en-US";
  u.pitch = baby ? 1.9 : 1;
  u.rate = baby ? .9 : 1;
  synth.speak(u);
}
$("sound").onclick = () => toggleSound(!sound);
$("pause").onclick = () => post({kind:"pause",on:!paused},"/control");
$("stop").onclick = async () => {
  $("stop").disabled = true;
  if (await post({kind:"stop"},"/control")) {
    if (!finished) {
      connected = false;
      status("Saving…");
    }
  } else buttons();
};
$("reset").onclick = () => view?.controls.reset();
$("expand").onclick = () => document.fullscreenElement ? document.exitFullscreen() : $("scene").requestFullscreen();
$("expand").hidden = !document.fullscreenEnabled;

function words() {
  const kind = $("kind").value;
  const rows = last?.mind?.["grounded_"+kind] || [];
  $("feature").textContent = $("kind").selectedOptions[0].textContent;
  $("words").replaceChildren();
  for (const r of rows) {
    const row = document.createElement("tr");
    for (const value of [r.word,r.means,r.p.toFixed(2),r.n]) row.append(element("td",value));
    $("words").append(row);
  }
  $("words").closest("table").hidden = rows.length===0;
  $("empty").hidden = rows.length>0;
  $("empty").querySelector("span").textContent = config.learn ? "No grounded words yet" : "Learning is off";
}
$("kind").onchange = words;

function readouts(rec,current) {
  const {mind,infant} = rec;
  $("turn").textContent = "Turn "+rec.t;
  $("focus").querySelector("span").textContent = "Looking at "+name(infant.gaze).toLowerCase();
  $("heard").textContent = infant.heard;
  $("cuts").replaceChildren(...(mind?.segmented || []).map(s => element("span",s)));
  $("bars").replaceChildren();
  for (const [id,p] of infant.attention_top) {
    const row = element("div","");
    row.className = "bar";
    const track = element("span","");
    const fill = element("b","");
    fill.style.width = p*100+"%";
    track.append(fill);
    row.append(element("label",name(id)),track,element("output",Math.round(p*100)+"%"));
    $("bars").append(row);
  }
  if (!mind) return;
  $("bindings").textContent = mind.bindings+(mind.bindings===1 ? " binding" : " bindings");
  const {passed=0,...other} = mind.gate_log;
  $("passed").textContent = passed+" passed";
  $("blocked").textContent = Object.values(other).reduce((a,b)=>a+b,0)+" blocked";
  $("tally").replaceChildren();
  for (const [reason,count] of Object.entries(other)) {
    $("tally").append(element("div",reason.replaceAll("_"," ")+" · "+count));
  }
  if (!Object.keys(other).length) $("tally").textContent="No blocked turns yet.";
  $("binding").hidden = true;
  $("gate").classList.remove("flash");
  if (mind.new_binding && !current) {
    $("binding").textContent = mind.segmented.join(" · ")+" → "+name(mind.binding_target);
    $("binding").hidden = false;
    void $("gate").offsetWidth;
    $("gate").classList.add("flash");
    clearTimeout(flashTimer);
    flashTimer = setTimeout(() => $("binding").hidden=true,1500);
  }
  words();
}

function turn(rec, current=false) {
  last = rec;
  if (!human() || current) selected = rec.caregiver.attending_to || "baby";
  view.turn(rec,current);
  readouts(rec,current);
  buttons();
  if (current) return;
  if (rec.caregiver_action_error || rec.caregiver.error) toast(rec.caregiver_action_error || rec.caregiver.error);
  const utterance = rec.caregiver.utterance;
  if (view.sounds.length || (utterance && !human())) synth?.cancel();
  if (config.babble_sound || human()) speak(view.sounds.join(" "),true);
  if (utterance) {
    $("speech").textContent = utterance;
    $("speech").dataset.who = human() ? "You" : "Caregiver";
    $("speech").hidden = false;
    clearTimeout(speechTimer);
    speechTimer = setTimeout(() => $("speech").hidden=true,2100);
    if (!human()) speak(utterance,false);
  }
}

function pause(on) {
  paused = view.paused = on;
  view.dirty = true;
  view.clock.getDelta();
  if (paused) synth?.cancel();
  status(on ? "Paused" : human() ? "Live" : "Watching");
}
events.addEventListener("hello", e => {
  config = JSON.parse(e.data);
  connected = true;
  if (!view) {
    view = new NurseryView($("view"), config,select,model.scene);
    $("loading").hidden = true;
    toggleSound(config.babble_sound || !human());
    $("selected").replaceChildren(...["baby",...config.objects.map(o=>o.id)].map(id => {
      const option = element("option",name(id));
      option.value = id;
      return option;
    }));
    if (!human()) {
      $("text").placeholder = "Watching the "+config.caregiver_backend+" caregiver";
      $("hint").textContent = "Watch mode · The "+config.caregiver_backend+" caregiver controls speech and play.";
    }
    $("gate").hidden = !config.learn;
    words();
  }
  if (config.current) turn(config.current,true);
  if (config.paused) {
    view.paused = false;
    view.baby.idle(.6);
    view.frame();
  }
  pause(config.paused);
});
events.addEventListener("turn", e => turn(JSON.parse(e.data)));
events.addEventListener("state", e => pause(JSON.parse(e.data).paused));
events.addEventListener("end", e => {
  finished = view.paused = true;
  synth?.cancel();
  events.close();
  status(JSON.parse(e.data).saved ? "Saved" : "Save failed");
});
events.onerror = () => {
  if (finished) return;
  connected = false;
  if (view) {
    view.paused = true;
    status("Reconnecting");
  }
};
