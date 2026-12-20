// Capture a live, connected desktop view from a fresh browser process.
import { spawn } from "node:child_process";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [chrome,profile,output,verifyViews]=process.argv.slice(2);
const conversation=verifyViews==="--verify-conversation";
const roleplay=verifyViews==="--verify-roleplay";
const multiplayer=verifyViews==="--verify-multiplayer" || conversation || roleplay;
const address="http://127.0.0.1:8085/#"+(multiplayer?"multiplayer":"imagination");
const browser=spawn(chrome,["--headless","--disable-gpu","--disable-extensions","--no-first-run",
    "--hide-scrollbars","--window-size=1440,1000","--remote-debugging-port=0",
    "--user-data-dir="+profile,address],{windowsHide:true,stdio:"ignore"});
let socket;
const deadline=Date.now()+45000;
const pending=new Map();
let serial=0;
function call(method,params={}) {
    const id=++serial;
    const reply=new Promise((resolve,reject)=>pending.set(id,{resolve,reject}));
    socket.send(JSON.stringify({id,method,params}));
    return reply;
}
async function waitFor(read) {
    while(Date.now()<deadline){
        if(browser.exitCode!==null)throw Error("The capture browser exited");
        const value=await read().catch(()=>null);
        if(value)return value;
        await delay(300);
    }
    throw Error("The connected manager did not render its active imagination");
}
try {
    const port=await waitFor(async()=>Number((await readFile(join(profile,"DevToolsActivePort"),"utf8")).split(/\r?\n/)[0]));
    const target=await waitFor(async()=>(await (await fetch("http://127.0.0.1:"+port+"/json/list")).json())
            .find(target=>target.type==="page"&&target.url.startsWith("http://127.0.0.1:8085/")));
    socket=new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((resolve,reject)=>{socket.onopen=resolve;socket.onerror=reject});
    socket.onmessage=event=>{
        const msg=JSON.parse(event.data);
        const request=pending.get(msg.id);
        if(!request)return;
        pending.delete(msg.id);
        if(msg.error)request.reject(Error(msg.error.message));else request.resolve(msg.result);
    };
    await call("Page.enable");
    if(multiplayer){
        const evaluate=async expression=>(await call("Runtime.evaluate",{expression,returnByValue:true})).result.value;
        await waitFor(()=>evaluate("!document.querySelector('#multiplayerView').hidden && localPolicyConfirmed && remoteLoaded"));
        const profile=await evaluate("document.getElementById('remoteAccount').value");
        let status;
        if(roleplay){
            const select=profile=>evaluate("(()=>{const s=document.getElementById('rpProfile');s.value="+JSON.stringify(profile)+";s.onchange();return true})()");
            await select("lotc");
            await waitFor(()=>evaluate("document.getElementById('rpTopics').textContent.includes('/help professions')"));
            await select("fables");
            await waitFor(()=>evaluate("document.getElementById('rpTopics').textContent.includes('/togglereceptionindicator')"));
            if(!await evaluate("['rpVisit','rpCharacter','rpConnect'].every(id=>document.getElementById(id).disabled)"))throw Error("Live roleplay actions are enabled");
            await evaluate("document.getElementById('rpDetails').open=true;document.getElementById('rpDetails').scrollIntoView({block:'center'})");
            status=await evaluate("document.getElementById('rpStatus').textContent");
        }else if(conversation){
            const controls=await evaluate(`(()=>{
                const mode=document.querySelector('#remoteChatMode'), companion=document.querySelector('#remoteCompanion');
                const original=[mode.value,companion.value];companion.value='';
                const valid={};for(const value of ['social','replies','companion']){
                    mode.value=value;mode.onchange();valid[value]=companion.checkValidity();
                }
                mode.value=original[0];companion.value=original[1];mode.onchange();
                return valid;
            })()`);
            if(!controls.social || !controls.replies || controls.companion) throw Error('Companion selection is incorrect for one or more conversation modes');
            status=await evaluate("document.querySelector('#remoteStatus').textContent");
        }else{
            const permitted=await evaluate(`(()=>{
                const host=document.querySelector('#remoteAddress'), probe=document.querySelector('[data-remote=probe]');
                const previous=host.value;
                const canProbe=address=>{host.value=address;host.dispatchEvent(new Event('input'));return !probe.disabled};
                const allowed=['localhost:25565','127.0.0.1','[::1]'].every(canProbe);
                const blocked=['example.invalid','127.0.0.1.example.invalid','127.256.1.1','[::2]','talonworld.xyz:25565'].every(address=>!canProbe(address));
                const authButton=document.querySelector('[data-remote=authenticate]'), connectButton=document.querySelector('[data-remote=connect]');
                const protectedButtons=authButton.disabled && connectButton.disabled;
                const scoped=canProbe('talonworld.xyz:25888')===talonAvailable && !authButton.disabled===talonAvailable && !connectButton.disabled===talonAvailable;
                canProbe(previous);
                return allowed && blocked && protectedButtons && scoped;
            })()`);
            if(!permitted)throw Error("The manager did not enforce its multiplayer destination policy");
            status=await evaluate("document.querySelector('#remoteNetwork').textContent");
        }
        const check=await evaluate("({server:document.querySelector('#remoteAddress').value,companion:document.querySelector('#remoteCompanion').value,signIn:!!document.querySelector('[data-remote=authenticate]'),connect:!!document.querySelector('[data-remote=connect]'),disconnect:!!document.querySelector('[data-remote=disconnect]'),tell:document.querySelector('#remoteTell').textContent})");
        const capture=await call("Page.captureScreenshot",{format:"png"});
        await writeFile(output,Buffer.from(capture.data,"base64"));
        console.log(JSON.stringify({profile,status,conversationSettingsVerified:conversation,...check}));
    }else{
    const context=await waitFor(async()=>{
        const tree=await call("Page.getFrameTree");
        const frame=tree.frameTree.childFrames?.find(child=>child.frame.url.startsWith("http://127.0.0.1:8084/brain"));
        if(!frame)return false;
        const world=await call("Page.createIsolatedWorld",{frameId:frame.frame.id,worldName:"CardinalCapture"});
        const check=await call("Runtime.evaluate",{contextId:world.executionContextId,returnByValue:true,
            expression:"Boolean(document.getElementById('mindImage')?.dataset.frame && !document.getElementById('sceneInfluence').hidden)"});
        return check.result.value?world.executionContextId:false;
    });
    if(verifyViews==="--verify-views"){
        const evaluate=async expression=>(await call("Runtime.evaluate",{contextId:context,returnByValue:true,expression})).result.value;
        const inspect=()=>evaluate("(()=>{const c=document.getElementById('mindImage'),e=document.getElementById('eyeImage');return {width:c.width,height:c.height,frame:c.dataset.frame||'',eyeWidth:e.width,eyeHeight:e.height,eye:e.dataset.exposure||''}})()");
        const select=mode=>evaluate("(()=>{const s=document.getElementById('visualPath');s.value="+JSON.stringify(mode)+";s.dispatchEvent(new Event('change'));return true})()");
        await select("exposure");
        const stimulus=await waitFor(async()=>{const r=await inspect();return r.width>=768&&r.height>=768&&r.eyeWidth===1920&&r.eyeHeight===1080&&r.eye.includes("kind=eye")&&r.frame.includes("kind=imagination")?r:false;});
        await evaluate("document.getElementById('fullEye').click()");
        await waitFor(()=>evaluate("document.getElementById('imageDialog').open && document.getElementById('nativeImage').naturalWidth===1920"));
        await evaluate("document.getElementById('actualPixels').click()");
        const actualWidth=await waitFor(()=>evaluate("document.getElementById('nativeImage').getBoundingClientRect().width===1920?1920:0"));
        await evaluate("document.getElementById('closeImage').click()");
        await select("intrinsic");
        const intrinsic=await waitFor(async()=>{const r=await inspect();return r.width===32&&r.frame.includes("daydream.png")?r:false;});
        await select("exposure");
        await waitFor(async()=>{const r=await inspect();return r.width>=768&&r.frame.includes("kind=imagination");});
        console.log(JSON.stringify({stimulus,intrinsic,actualWidth}));
    }
    await delay(250);
    const shot=await call("Page.captureScreenshot",{format:"png",captureBeyondViewport:false});
    await writeFile(output,Buffer.from(shot.data,"base64"));
    }
} finally {
    if(socket?.readyState===WebSocket.OPEN){
        socket.send(JSON.stringify({id:++serial,method:"Browser.close"}));
        socket.close();
    }else browser.kill();
}
