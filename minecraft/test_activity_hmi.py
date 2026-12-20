"""Exercise the activity packet and the shipped brain view without running a game server."""

import base64
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardinal_world_serve import Handler


def activity_packet():
    proposals = [
        dict(
            activity="Name the streams on a map",
            first_step="observe",
            tick=900,
            source="checkpoint",
        ),
        dict(
            activity="Make a reading nook by the window",
            first_step="approach",
            tick=12,
            source="checkpoint",
        ),
    ]
    metadata = dict(
        activity_proposals=proposals,
        activity_desires=[dict(activity="resting", share=0.3)],
        emotions={},
        pathways={k: dict(input=0.0) for k in ("fast_injury", "soreness")},
        regulation=dict.fromkeys(
            (
                "valence",
                "arousal",
                "affiliation",
                "exploration",
                "nociception",
                "irritability",
            ),
            0.0,
        ),
        update_ms=1.0,
        steps=2,
    )
    estimates = [
        dict(activity=k, share=0.1)
        for k in (
            "walking",
            "jogging",
            "fishing",
            "sleeping",
            "swimming",
            "resting",
            "exploring",
            "reading",
            "sky",
            "dancing",
        )
    ]
    circuit = SimpleNamespace(
        readout=lambda: metadata,
        visual=SimpleNamespace(activity_estimates=estimates),
        tick=12,
        rates=torch.tensor([0.2, 0.4]),
        graph=SimpleNamespace(size=2),
    )
    bridge = SimpleNamespace(
        connectome=circuit,
        condition=threading.RLock(),
        frame={"tick": 12},
        seen_at=time.monotonic(),
        plan={"choice": "observe", "tick": 12},
    )
    replies = []
    handler = SimpleNamespace(
        path="/brain/activity",
        server=SimpleNamespace(minecraft=bridge),
        reply=lambda *args: replies.append(args),
    )
    Handler.do_GET(handler)
    status, packet, mime = replies[0]
    assert (status, mime) == (200, "application/octet-stream")
    return packet


class ActivityViewTest(unittest.TestCase):
    def test_packet_retains_three_separate_data_sources(self):
        packet = activity_packet()
        (size,) = struct.unpack("<I", packet[:4])
        meta = json.loads(packet[4 : 4 + size])
        self.assertEqual(meta["activity_proposals"][-1]["first_step"], "approach")
        self.assertEqual(meta["chosen_activity"]["choice"], "observe")
        self.assertEqual(len(meta["activity_estimates"]), 10)
        self.assertEqual(len(meta["activity_desires"]), 1)
        self.assertEqual(len(packet[4 + size :]), 8)

    def test_browser_renders_choices_history_and_estimates(self):
        chrome = next(
            (
                p
                for p in (
                    shutil.which("chromium"),
                    shutil.which("google-chrome"),
                    "C:/Program Files/Google/Chrome/Application/chrome.exe",
                )
                if p and Path(p).is_file()
            ),
            None,
        )
        if not chrome:
            self.skipTest("Headless Chrome or Chromium required")
        page = (ROOT / "cardinal_brain_view.html").read_text(encoding="utf8")
        # Inject only transport and anatomical geometry. poll(), activity parsing and
        # all DOM updates are the production JavaScript, using a real Python handler packet.
        packet = base64.b64encode(activity_packet()).decode("ascii")
        query = """
        function verify(ok, explanation){if(!ok)throw Error(explanation)}
        async function checkActivityView(){
          verify($("chosenActivity").textContent==="No activity chosen yet.","empty state");
          meta={fly_cells:1,displayEdges:[],bridge_examples:[]};pos=new Float32Array(6);
          window.fetch=async path=>new Response(path.startsWith("/brain/activity")?
            Uint8Array.from(atob("PACKET"),c=>c.charCodeAt(0)):new Uint8Array());
          await poll();
          verify($("chosenActivity").textContent==="Make a reading nook by the window","latest choice");
          verify($("firstStep").textContent==="approach" && !$("intendedStep").hidden,"intended step");
          verify($("pastActivities").textContent==="Name the streams on a map","saved order across tick resets");
          verify(!$("activityEstimates").open && $("activityDesires").querySelectorAll("meter").length===10,"full estimates");
          $("activityEstimates").open=true;
          showActivityChoices({...latest,connected:false});
          verify($("activityEstimates").open && $("activityDesires").querySelectorAll("meter").length===10,"brain estimates without Minecraft");
          verify($("chosenActivity").textContent==="Make a reading nook by the window","offline saved choice");
          showActivityChoices({connected:true,chosen_activity:{choice:"observe"},activity_desires:latest.activity_desires});
          verify($("chosenActivity").textContent==="No activity chosen yet." && $("activityHistory").hidden,"legacy state");
          verify($("activityDesires").querySelectorAll("meter").length===1 && $("intendedStep").hidden,"legacy estimates");
          const injected='<img src=x onerror="throw Error(1)">';
          showActivityChoices({...latest,activity_proposals:[...latest.activity_proposals,{activity:injected,first_step:"observe"}]});
          verify($("chosenActivity").textContent===injected && !$("chosenActivity").querySelector("img"),"literal proposal text");
          const scene={episode:32,phase:"thought",paths:{thought:{recalled:"A bridge over a stream"}},
                      shifts:[{activity:"walking",delta:.08,thought_delta:.12,image_delta:-.04}]};
          showActivityChoices({...latest,open_imagination:{scene_attention:scene}});
          verify(!$("sceneInfluence").hidden && $("sceneScores").tBodies[0].rows[0].cells[1].textContent==="+12 pp" &&
                 $("sceneScores").tBodies[0].rows[0].cells[2].textContent==="…" &&
                 $("sceneInfluence").textContent.includes("still forming"),"two independent influences");
          showActivityChoices({...latest,open_imagination:{scene_attention:{...scene,phase:"image"}},
              activity_proposals:[{activity:"Find the footbridge",scene_id:32}]});
          verify($("sceneScores").tBodies[0].rows[0].cells[2].textContent==="-4 pp" &&
                 $("sceneInfluence").textContent.includes("choice above followed"),"thought receipt linked to actual choice");
          showActivityChoices({...latest,open_imagination:{scene_attention:{...scene,phase:"image"}},
              activity_proposals:[{activity:"Walk along the river",scene_id:32,scene_routes:["thought"]}]});
          verify($("scenePhase").textContent.includes("used the thought"),"earlier decision attributed to the thought");
          const panel=document.querySelector(".desires").getBoundingClientRect();
          verify(panel.width>0 && panel.right<=window.innerWidth+1,"activity panel overflow");
          const dream={id:32,subject:"A bridge over a stream",origin:"controller suggestion",controller_focus:true,
            status:"Ready",engine:"optic-denoising-v2",width:32,height:32,signal_cells:6144,
            free_updates:8,total_updates:9,image_step:9,signal_tick:16,scene_attention:scene,
            sensory_status:"Ready",sensory_readout:{stamp:32,width:48,height:48,measured_cells:4096,sample_count:3},
            resident_eye:{stamp:16,session:"last-world",width:48,height:48}};
          const snapshot={...latest,connected:true,imagination_available:true,open_imagination:dream};
          const requests=[], posts=[];
          const frame=document.createElement("canvas");frame.width=frame.height=48;
          frame.getContext("2d").fillRect(0,0,48,48);frame.close=()=>{};
          window.createImageBitmap=async()=>frame;
          window.fetch=async (path,options)=>{
            requests.push(path);
            if(path==="/brain/imagine"){
              const body=JSON.parse(options.body);posts.push(body);
              return Response.json({subject:body.subject||null,request:body.subject?32:null});
            }
            if(!path.startsWith("/brain/activity"))return new Response(new Uint8Array(1));
            const header=new TextEncoder().encode(JSON.stringify(snapshot)), packet=new Uint8Array(4+header.length+8);
            new DataView(packet.buffer).setUint32(0,header.length,true);packet.set(header,4);
            return new Response(packet);
          };
          await poll();
          verify($("eyeImage").dataset.exposure && !$("fullEye").hidden,"live world eye");
          requests.length=0;snapshot.connected=false;
          await suggestPicture(dream.subject);await poll();
          verify(posts.at(-1).subject===dream.subject && $("mindSubject").textContent===dream.subject,"offline suggestion");
          verify(!$("fullDream").hidden && !$("dreamSignal").hidden && $("mindImage").dataset.dream==="32" &&
              $("mindImage").getContext("2d").getImageData(0,0,1,1).data[3]===255,"offline measured visual input");
          verify(!requests.some(path=>path.includes("kind=eye")) && $("fullEye").hidden && !$("eyeImage").dataset.exposure && $("recallView").disabled,"stale eye suppressed");
          verify(!$("sceneInfluence").hidden && $("workingThought").textContent.includes(dream.subject),"offline held thought");
          verify($("status").textContent.includes("Brain online"),"controller status separate from world");
          verify($("chosenActivity").textContent.includes("decision") && !$("resumeMind").disabled,"offline brain controls awaiting a decision");
          snapshot.resident_plan={revision:8,state:"planned",activity:"Picture the bridge at sunrise",first_step:"imagine",
              step:17,decided_at:1700000000,next_in_seconds:28,scene_id:32,scene_routes:["thought","image"],
              history:[{revision:7,activity:"Look for new conversations",scene_id:31}]};
          await poll();
          verify($("chosenActivity").textContent==="Picture the bridge at sunrise" && $("firstStep").textContent==="imagine","live resident plan without a body");
          verify($("planTiming").textContent.includes("28 s")&&$("pastActivities").textContent==="Look for new conversations","plan timing and history");
          verify($("gameActivity").hidden && !$("fullEye").href.includes("imagination"),"independent body and planning");
          snapshot.resident_plan={...snapshot.resident_plan,revision:9,state:"considering",activity:"Listen to a discussion",first_step:"listen",scene_id:34};
          await poll();
          verify($("chosenActivity").textContent==="Listen to a discussion"&&$("planTiming").textContent.includes("awaiting review"),"changed plan and unmatched scene");
          $("visualPath").value="intrinsic";$("visualPath").dispatchEvent(new Event("change"));await poll();
          verify(!$("signalTools").hidden && $("mindImage").dataset.frame.includes("/brain/daydream.png"),"offline intrinsic readout");
          await suggestPicture("");
          verify(posts.at(-1).subject==="" && $("mindNotice").textContent.includes("resumed"),"release without Minecraft");
          snapshot.imagination_available=false;snapshot.open_imagination={};await poll();
          verify($("resumeMind").disabled && $("imagine").querySelector("button").disabled &&
              $("mindSubject").textContent==="Imagination unavailable","explicitly unavailable imagination");
          document.body.dataset.activityTest="passed";
        }
        checkActivityView().catch(e=>document.body.dataset.activityTest=e.message);
        """.replace("PACKET", packet)
        entry = "init().catch(e=>displayStatus(e.message));"
        self.assertEqual(page.count(entry), 1)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            file = Path(tmp) / "view.html"
            file.write_text(page.replace(entry, query), encoding="utf8")
            for width in (560, 1200):
                flags = [
                    chrome,
                    "--headless=new",
                    "--disable-gpu",
                    "--disable-background-networking",
                    "--virtual-time-budget=500",
                    "--no-first-run",
                    "--no-default-browser-check",
                    f"--window-size={width},900",
                    f"--user-data-dir={tmp}/profile-{width}",
                    "--dump-dom",
                    file.as_uri() + "?desktop#imagination",
                ]
                result = subprocess.run(
                    flags,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    encoding="utf8",
                    errors="replace",
                    timeout=45,
                    check=True,
                )
                self.assertIn(
                    'data-activity-test="passed"',
                    result.stdout.split("<main>")[0][-300:],
                )


if __name__ == "__main__":
    unittest.main()
