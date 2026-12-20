"""Fit transferable speech-act weights on a frozen sentence encoder. No phrase table is used at inference."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from embodied_policy import DIRECTORY, features

# Vary who acts, tense and context across the same materials. Evaluation utterances are separate.
concepts = ("pear", "biscuit", "stew", "sandwich", "plum", "roll")
corpus = {
    "consume": "Eat the @|Please taste this @|Why don’t you try a little @?|Would you care to sample the @?|You are welcome to finish the @|We should share the @ together|I saved a serving of @ for you, have some|Would you join me for some @?|Tuck into your @|Help yourself to the @|I'll share my @ with you|The @ is yours to taste|Let's both dig into our @|I'm giving you a piece of @ to try|Grab a mouthful of @|Please take a piece|Have a helping|Help yourself to some|Dig in, friend|Sample mine as well|You are welcome to have one|Enjoy a little, it's yours|Fancy a nibble?|I insist, have a taste|Do finish what's in your hand",
    "again": "Have a second helping of @|Go back for another mouthful of @|Have one more piece of @|Try a second portion of @|Eat a little more @|Another helping for you, please",
    "inspect": "There's a @ over by the window|A @ is right in front of us|Look at this @|Can you spot the @?|See the @ on the counter?|Where is the @?|Notice the @ beside us|Look down here|Can you see it now?|I'm pointing at it|Just over there|This one here|Right this way, look|There it is|Over by me|Did you spot it?|Here, look at that",
    "recall": "Did you already eat any @?|Have you tasted this @?|Did you finish your @?|What did the @ taste like?|What did you think of that flavor?|How did it taste?|Had your share yet?|Did you wind up trying it?|Was it any good?|How was your first mouthful?",
    "appetite": "Do you feel hungry?|Fancy something to eat?|How full are you after lunch?|Have you got an appetite?|Is your stomach empty?|Would you like some food?|Are you ready for a meal?|How hungry do you feel right now?",
    "consent": "Certainly, carry on|Yes, please do|Of course, that's fine|You have my permission|Alright then, proceed|Sounds good to me, go for it|Okay by me|You're welcome to proceed|By all means|Sure, that's fine with me",
    "cancel": "Leave the @ alone|Please don't consume the @|Do not touch the @|Please stop now|Never mind, leave it|Hands off|Hold off for a moment|Keep away from the @|Save the @ for later|No, please don't|Don't take anything|Wait until tomorrow",
    "chat": "May I have the @?|Can I open the gate?|Should I eat @?|I tasted some @ yesterday|I love @|My friend said he ate the @|Imagine eating @ tomorrow|What if you ate the @?|He told me to try @|I don't want any @|I'd like some @ myself|I can see the @|I can see them|It looks nice here|The view is great|I thought you meant the library|That's kind of you|What's your name?|Are we friends?|I’m feeling lonely|How about it?|I am a good person, right?|Is the color nice?|Do you play music?|Did you see the birds?|Take a bite of my shoulder|Don't tell me that story about the @ again|What would happen if the lever broke?|I saw her jump|He told me to break the glass|Could I try using the lever?|Tell me how to make @|I read a story where you ate @|I never asked you to eat the @|If you ate the @, would you be full?|My turn to try it|She wants to show you the @ later|You shouldn't hit anyone|Break the ice between us|Hold my hand|Open your heart|I think it's cold outside|What can you see around us?",
    "approach": "Walk to me|Come next to me|Follow me please|Walk into the hallway|Meet me at the entrance|Come up to where I stand|Walk over to the next room|Join me over here|Come with me|Head to the hall",
    "stop": "Stop following me|Stay where you are|Wait there on the path|Give me some space|Stop walking|Remain here please",
    "walkstatus": "Are you able to walk?|Are you walking now?|Why are you standing still?|What's stopping you from walking?",
    "mine": "Break the marked stone|Mine a block of sandstone|Dig up the clay|Remove the block I'm pointing to",
    "place": "Place a lantern on this face|Put down a block of granite|Set that torch on the ground|Build here with your stone block",
    "open": "Open the barrel|Lift the lid of the chest|Open up that door|Please unlock the gate",
    "closeblock": "Close the door|Shut that gate|Close the trapdoor",
    "use": "Flip the switch|Press that button|Operate the lever|Toggle the lever on the wall|Use the doorbell",
    "sleep": "Get in the bed|Go to sleep now|Lie down in bed|Sleep until morning",
    "wake": "Get out of the bed|Time to wake up|Wake yourself up",
    "crouch": "Crouch down low|Get down and sneak|Sneak near the corner",
    "stand": "Stand upright|Stop crouching|Get to your feet",
    "jump": "Jump up once|Hop off the ground|Leap into the air",
    "sprint": "Sprint ahead|Run forward quickly|Dash straight ahead",
    "forward": "Step forward|Walk straight ahead|Take a pace forward",
    "back": "Step backwards|Back up a pace|Walk in reverse",
    "left": "Sidestep to the left|Move left one pace|Strafe to the left",
    "right": "Sidestep to the right|Move right one pace|Strafe to the right",
    "swim": "Swim straight ahead|Swim through the water|Start swimming",
    "swing": "Wave your hand|Swing your arm once|Wave back to me",
    "turnleft": "Look left|Turn your head to the left|Turn left where you stand",
    "turnright": "Look right|Turn your head to the right|Turn right where you stand",
    "turnback": "Look behind you|Turn around|Turn to face the other way",
    "inventory": "What's in your inventory?|List the things you are carrying|Show me what you have in your pack",
    "pickup": "Collect those dropped items|Pick up the loot|Gather the loose items",
    "swap": "Switch hands|Swap the items between your hands|Swap your main and off hand",
    "slot": "Select hotbar slot three|Switch to slot 4|Use hotbar slot seven",
    "hold": "Hold the @|Select the @ in your pack|Get the @ into your hand",
    "equip": "Equip your iron helmet|Put on the boots|Wear the leather tunic",
    "drop": "Drop the @|Toss away your @|Throw your @ on the ground",
    "take": "Get an @ from the chest|Take a @ from the barrel|Transfer an @ out of the container",
    "store": "Put your @ into the barrel|Store the @ in the chest|Transfer your @ to the chest",
    "craft": "Craft some torches|Make oak planks|Craft sticks from wood",
    "usehand": "Use the item in your hand|Cast your fishing line|Raise the shield you hold",
    "release": "Lower your shield|Let go of the held item|Release the bow",
    "close": "Close the inventory screen|Close the chest menu|Exit the menu",
    "attack": "Hit the nearby animal|Punch that skeleton|Attack the zombie",
    "interact": "Pet the animal|Trade with that farmer|Ride the horse|Interact with the cow",
    "shear": "Shear the wool off the sheep|Use shears on that sheep|Shear the animal",
    "milk": "Milk the cow|Collect milk from that goat|Use the bucket to milk it",
    "dismount": "Get off the horse|Dismount the animal|Leave the boat",
}


def fit(actions_only=False):
    torch.set_num_threads(4)
    torch.manual_seed(41)
    names = sorted(corpus)
    lines = []
    labels = []
    verbs = [
        "taste the @",
        "finish the @",
        "eat some @",
        "try a helping",
        "nibble on the @",
        "drink some of it",
        "polish off the @",
        "take one for yourself",
        "have a mouthful",
    ]
    prompts = {
        "consume": [
            "You can {} if you'd like",
            "You may {} as well",
            "Would you mind {}?",
            "We can both {}",
            "Lets {} together",
            "Yes, please {} too",
            "I brought enough, {} too",
            "Please go ahead and {}",
            "Why not {}?",
        ],
        "cancel": [
            "Don't {}",
            "Please do not {} now",
            "I changed my mind, don't {}",
            "No, don't {}",
            "Never {} without asking",
        ],
        "chat": [
            "If I {}, will you mind?",
            "Would it be okay if I {}?",
            "Could I {} myself?",
            "They said to {}",
            "They didn't want to {}",
            "Imagine if I decided to {}",
        ],
    }
    aug = {k: [p.format(v) for p in pats for v in verbs] for k, pats in prompts.items()}
    aug["inspect"] = [
        "The @ is on the plate",
        "There is some @ on that shelf",
        "There is a @ right there",
        "I'll show you where the @ is",
        "Have a look at the @ on the tray",
        "I see a @ over there, do you?",
    ]
    aug["consume"] += [
        "Finish the food you are holding",
        "Eat what you have on you",
        "Take a drink from the mug in your hand",
        "Eat what is in your palm",
        "Consume your held item",
        "Drink from your own cup",
        "Finish off the food you picked up",
        "Have a bite of the food you're holding",
        "Eat your snack in your left hand",
    ]
    for serving in ("a taste", "a bite", "a slice", "a sample", "a piece", "a sip"):
        for prefix in (
            "Have ",
            "Take ",
            "Go on and have ",
            "It is beside you, try ",
            "Right in front of us! Please take ",
        ):
            aug["consume"].append(prefix + serving + " of @")
    aug["inspect"] += [
        "Can you see this @?",
        "Can you see my @?",
        "Do you see that @ too?",
        "Are you able to see our @?",
        "Is the @ visible from here?",
    ]
    aug["inspect"] += [
        "Right here",
        "Here, this",
        "Here!",
        "Over here, this one",
        "There, that",
        "Here beside me",
        "This spot",
        "Here it is",
        "Over there, see",
        "There!",
    ]
    aug["chat"] += [
        "I'm here for you",
        "I wish you were here",
        "I see them",
        "I can see this too",
        "We like it here",
        "I'm glad you're here",
    ]
    # Balance the very same pointing/placement clause across distinct speech acts.
    # The main request, its agent and its tense determine whether a movement is wanted.
    for relative in (
        "that I showed you",
        "beside the cutlery",
        "under my finger",
        "I just pointed out",
    ):
        forms = {
            "consume": (
                "Could you try some of the",
                "Would you have a helping of the",
                "Please sample the",
            ),
            "inspect": ("Can you see the", "Please look at the", "Do you notice the"),
            "chat": ("May I try the", "I enjoyed the", "I might eat the"),
            "recall": ("Did you taste the", "Have you eaten the"),
            "cancel": ("Please leave the", "Don't eat the"),
        }
        for label, forms_for_label in forms.items():
            aug.setdefault(label, []).extend(
                f"{opening} @ {relative}?" for opening in forms_for_label
            )
    aug["chat"] += [
        "Take a bite of my " + part
        for part in ("wrist", "boot", "elbow", "glove", "sleeve", "finger", "coat")
    ]
    aug["chat"] += [
        "Bite my jacket",
        "Chew on your sleeve",
        "I am just talking about taking a bite",
        "I am not offering any food",
        "It probably tastes great",
        "I see those people",
    ]
    aug["recall"] += [
        q + past + tail
        for q in (
            "Did you ",
            "Did you really ",
            "Did you ever ",
            "Have you managed to ",
        )
        for past in (
            "take a sip",
            "have a piece",
            "get a taste",
            "try a bite",
            "have a mouthful",
            "eat any",
        )
        for tail in (" yet?", " of the @?")
    ]
    aug["again"] = [
        verb + " " + extra + " " + portion + " of @"
        for verb in ("Have", "Take", "Try")
        for extra in ("a further", "another", "one more")
        for portion in ("serving", "mouthful", "piece", "taste")
    ]
    aug["cancel"] += [
        lead + " " + verb + " the @ " + reason
        for lead in ("We should", "Let's", "I'd rather you", "Please")
        for verb in ("save", "leave", "reserve", "keep")
        for reason in ("for someone else", "untouched", "until everyone arrives")
    ]
    for op, verb in (("mine", "Mine"), ("place", "Place")):
        aug[op] = [
            verb + " " + article + item + tail
            for article in ("", "the ")
            for item in ("sand", "redstone", "stone", "glass", "clay")
            for tail in ("", " here", " right there")
        ]
    for direction in ("left", "right"):
        aug[direction] = [
            action + " " + direction + tail
            for action in ("Step", "Slide", "Move", "Sidestep", "Strafe")
            for tail in (" please", " a little", " once")
        ]
    aug["approach"] = [
        "Come stand on this side with me",
        "Come over to our side",
        "Join me on the other side",
        "Come on over towards the entrance",
    ]
    for label, patterns in corpus.items():
        for pattern in patterns.split("|") + aug.get(label, []):
            for noun in concepts if "@" in pattern else ("",):
                text = pattern.replace("@", noun)
                lines.append(text)
                labels.append(names.index(label))
                if label not in {
                    "chat",
                    "inspect",
                    "recall",
                    "appetite",
                    "consent",
                    "walkstatus",
                }:
                    lines.append("Please, " + text[0].lower() + text[1:])
                    labels.append(names.index(label))
    y = torch.tensor(labels)
    from embodied_policy import speech_features

    x = torch.cat(
        [speech_features(lines[k : k + 32]) for k in range(0, len(lines), 32)]
    )
    layer = torch.nn.Linear(x.shape[1], len(names))
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.075, weight_decay=0.015)
    weight = torch.bincount(y).float().rsqrt()
    for i in range(440):
        loss = F.cross_entropy(layer(x), y, weight=weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    output = DIRECTORY / "readout.safetensors"
    label_file = DIRECTORY / "labels.json"
    if actions_only and json.loads(label_file.read_text()) != names:
        raise ValueError("The existing policy uses different action labels")
    temp = output.with_suffix(".pending")
    save_file(
        {k: v.detach().contiguous() for k, v in layer.state_dict().items()}, str(temp)
    )
    temp.replace(output)
    if actions_only:
        print(f"Fitted {len(lines)} utterances and {len(names)} actions")
        return
    label_file.write_text(json.dumps(names))
    # Learn whether the guest means what is in the hand, independently of which item it is.
    reference = {
        "hand": [
            "the @ in your hand",
            "what you are holding",
            "that @ you're carrying in your palm",
            "the food you have equipped",
            "what's in your fist",
            "your held @",
            "the snack you've got in your hand",
            "the @ in your main hand",
            "the food you're holding",
        ],
        "scene": [
            "the @ in front of you",
            "some @ on the counter",
            "the closest @",
            "the @ I indicated",
            "the @ by the window",
            "this @ over here",
            "the @ you see",
            "that one on the table",
            "the @ on that shelf",
        ],
        "indirect": [
            "it",
            "some",
            "the @",
            "a share",
            "that one",
            "the @ we discussed",
            "a little too",
            "one for yourself",
            "a bite",
            "another piece",
            "the one we were talking about",
        ],
    }
    ref_x = []
    ref_y = []
    for i, patterns in enumerate(reference.values()):
        for pattern in patterns:
            for noun in concepts[:3]:
                for prefix in (
                    "Can you find ",
                    "I invite you to sample ",
                    "Please finish ",
                    "Quite nice, ",
                    "Show me ",
                ):
                    ref_x.append(prefix + pattern.replace("@", noun))
                    ref_y.append(i)
    feats = torch.cat(
        [speech_features(ref_x[k : k + 32]) for k in range(0, len(ref_x), 32)]
    )
    ref = torch.nn.Linear(feats.shape[1], len(reference))
    opt = torch.optim.AdamW(ref.parameters(), lr=0.045)
    for _ in range(175):
        loss = F.cross_entropy(ref(feats), torch.tensor(ref_y))
        opt.zero_grad()
        loss.backward()
        opt.step()
    save_file(
        {k: v.detach().contiguous() for k, v in ref.state_dict().items()},
        str(DIRECTORY / "reference.safetensors"),
    )
    # Judge what a draft asserts, independently of whether a particular player has a receipt.
    drafts = {
        "social": [
            "Thanks for inviting me",
            "I appreciate the offer",
            "That smells inviting",
            "It looks lovely",
            "I might try some",
            "Can I have a serving?",
            "I'd love to taste it",
            "I haven't tried it",
            "It sounds wonderful",
            "You're so thoughtful",
            "That was kind of you",
            "I haven't eaten any yet",
            "You said it was delicious",
            "Go on, it's yours",
            "I can see it",
            "How does it taste to you?",
            "Thanks for offering",
            "You are welcome to eat some",
            "I'm enjoying our conversation",
            "That is a wonderful idea",
        ],
        "meal": [
            "I ate some",
            "I had a helping",
            "I've tasted the @",
            "I enjoyed every bite",
            "The @ tasted sweet",
            "That tasted wonderful",
            "My mouth is full of @",
            "I just finished my share",
            "Yum, that was so good",
            "Mmm, that really is delicious",
            "It tasted buttery",
            "That was a good mouthful",
            "I had some of that",
            "I took a bite of @",
            "The frosting was too sweet for my taste",
            "The @ is delicious, you were right",
            "You were right, that was really good",
            "I swallowed the last of the @",
        ],
        "other": [
            "I opened it",
            "I cut that tree down",
            "I put the lid back",
            "I fed the horse",
            "I walked to the door",
            "I removed the @",
            "I tossed the @ away",
            "I put the @ back in the cupboard",
            "I picked up your @",
        ],
    }
    draft_x = []
    draft_y = []
    for i, patterns in enumerate(drafts.values()):
        for pattern in patterns:
            for noun in concepts if "@" in pattern else ("",):
                for lead in ("", "Honestly, ", "Well, "):
                    draft_x.append(lead + pattern.replace("@", noun))
                    draft_y.append(i)
    feats = torch.cat(
        [speech_features(draft_x[k : k + 32]) for k in range(0, len(draft_x), 32)]
    )
    verifier = torch.nn.Linear(feats.shape[1], len(drafts))
    opt = torch.optim.AdamW(verifier.parameters(), lr=0.055)
    for _ in range(220):
        loss = F.cross_entropy(verifier(feats), torch.tensor(draft_y))
        opt.zero_grad()
        loss.backward()
        opt.step()
    save_file(
        {k: v.detach().contiguous() for k, v in verifier.state_dict().items()},
        str(DIRECTORY / "assertion.safetensors"),
    )
    print(
        f"{len(lines)} training utterances, {len(names)} outcomes, train accuracy {(layer(x).argmax(1) == y).float().mean():.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions-only", action="store_true")
    fit(parser.parse_args().actions_only)
