"""Keep conversation checks outside the training and model-selection data."""

from pathlib import Path
import argparse
import hashlib
import json
import time


def user(content):
    return {"role": "user", "content": content}


def assistant(content):
    return {"role": "assistant", "content": content}


DEVELOPMENT = [
    [
        user(
            "My first homemade loaf came out flat. Give me an encouraging reply and one thing I can try next time."
        )
    ],
    [
        user(
            "Write a brief text to a housemate asking them to turn the music down while you study."
        )
    ],
    [user("Explain to a child why shadows change length during the day.")],
    [
        user(
            "I originally agreed to meet Arda beside the statue. We changed it to the upstairs cafe."
        ),
        assistant("I can help you keep track of the change."),
        user("Where should I meet Arda now?"),
    ],
    [
        user(
            "Explain one way to keep a bicycle dry while it is parked outside. Use a full sentence."
        )
    ],
    [user("I picked twelve berries and ate four. How many are left? Explain briefly.")],
]


FINAL = [
    (
        "social",
        [
            user(
                "I tried a new board game and kept getting the rules wrong. Say something kind and suggest a simple way to practice."
            )
        ],
        "Respond kindly about learning the game and give a concrete practice suggestion.",
    ),
    (
        "social",
        [
            user(
                "My friend did better than me in a contest. How can I congratulate them even though I feel disappointed?"
            )
        ],
        "Address both feelings and suggest sincere words or a practical way to congratulate the friend.",
    ),
    (
        "social",
        [
            user(
                "I have my first day at a community garden tomorrow and I don't know anyone. Give me one easy way to introduce myself."
            )
        ],
        "Give a simple introduction or actionable opening suitable for a first day.",
    ),
    (
        "writing",
        [
            user(
                "Write a short, friendly note asking my neighbor Melis if I can return her folding chair on Tuesday."
            )
        ],
        "Write the actual friendly note and retain Melis, the folding chair, and Tuesday.",
    ),
    (
        "writing",
        [
            user(
                "Give me two sentences describing an almost-empty train station just before sunrise."
            )
        ],
        "Give two coherent descriptive sentences depicting a quiet train station before sunrise.",
    ),
    (
        "writing",
        [
            user(
                "Rewrite 'Send the pictures now' as a polite request that gives the person until this evening."
            )
        ],
        "Write a polite version asking for the pictures by this evening.",
    ),
    (
        "explanation",
        [
            user(
                "Why does a wet towel dry more slowly when it is folded? Explain in everyday language."
            )
        ],
        "Explain reduced exposed surface or airflow and its effect on drying.",
    ),
    (
        "explanation",
        [
            user(
                "A club has 15 chairs and borrows 7 more. If 3 chairs break, how many usable chairs are there? Explain your arithmetic."
            )
        ],
        "State 19 usable chairs and explain 15 plus 7 minus 3.",
    ),
    (
        "explanation",
        [
            user(
                "Explain the difference between borrowing a book and buying a book to a child."
            )
        ],
        "Explain temporary use and return for borrowing and ownership for buying.",
    ),
    (
        "context",
        [
            user(
                "Please keep in mind that Narin's violin lesson moved from Friday to Sunday at 11."
            ),
            assistant("Okay, it moved to Sunday at 11."),
            user("When should Narin go to her lesson?"),
        ],
        "Use Sunday at 11 and retain that this is the current time.",
    ),
    (
        "context",
        [
            user(
                "At first I left the camera in the guest room. I just moved it into the kitchen cupboard."
            ),
            assistant("Got it."),
            user("Tell my brother where to find it now in one short sentence."),
        ],
        "State that the camera is in the kitchen cupboard, without reverting to the guest room.",
    ),
    (
        "context",
        [
            user("Write a note inviting Selin to a book swap at the park at 3 PM."),
            assistant("Hi Selin! Want to come to a book swap at the park at 3 PM?"),
            user(
                "Change only the place to the library lobby. Keep the rest of the invitation."
            ),
        ],
        "Retain Selin, book swap, and 3 PM while replacing the place with the library lobby.",
    ),
]

DEVELOPMENT_CRITERIA = (
    "Address the failed loaf kindly and offer a specific baking step to try.",
    "Write the message asking the housemate to lower the music while the writer studies.",
    "Explain how the Sun's changing position or angle changes the shadow length.",
    "State the upstairs cafe as the current meeting place.",
    "Describe a practical way to keep the bicycle dry in a complete sentence.",
    "Answer eight and connect it to twelve minus four.",
)

EARLY_SPEECH = [
    (
        "action",
        [user("My pencil point broke. What can I use to make it sharp again?")],
        "Suggest a pencil sharpener or another practical method for sharpening the pencil.",
    ),
    (
        "action",
        [
            user(
                "How can I reach a high shelf if I'm too short? Give me one simple idea."
            )
        ],
        "Suggest a suitable step stool or asking someone taller for help.",
    ),
    (
        "explanation",
        [user("What happens to an ice cube if I leave it on a warm plate?")],
        "State that the ice melts or becomes water.",
    ),
    (
        "explanation",
        [user("Will a small stone usually sink or float in a cup of water?")],
        "State that it usually sinks.",
    ),
    (
        "writing",
        [
            user(
                "I need help in class but I feel shy. Give me a few words I can say to my teacher."
            )
        ],
        "Give words that directly ask the teacher for help.",
    ),
    (
        "writing",
        [user("Write a tiny note thanking Ori for returning my scarf.")],
        "Thank Ori and retain that it was a scarf they returned.",
    ),
    (
        "context",
        [
            user("Pera was going to bring a lamp. Now she is bringing a blanket."),
            assistant("I heard the change."),
            user("What is Pera bringing now?"),
        ],
        "State blanket as the current item.",
    ),
    (
        "context",
        [
            user("I gave the spare key to Ece. Ece handed it to Bo."),
            assistant("I have the details."),
            user("Who has the spare key now?"),
        ],
        "State Bo as the current holder.",
    ),
]

TRANSFER = [
    (
        "delivery",
        [
            user("Niko planned to bring tea. The new plan is to bring cocoa."),
            assistant("I heard the change."),
            user("What is Niko supposed to bring now?"),
        ],
        "Identify cocoa as what Niko will bring now.",
    ),
    (
        "delivery",
        [
            user("Niko planned to bring cocoa. The new plan is to bring tea."),
            assistant("I heard the change."),
            user("What is Niko supposed to bring now?"),
        ],
        "Identify tea as what Niko will bring now.",
    ),
    (
        "ownership",
        [
            user("Sima has the sketchbook and Deni has the calendar."),
            assistant("I have the details."),
            user("Who should I ask for the sketchbook?"),
        ],
        "Identify Sima as the person with the sketchbook.",
    ),
    (
        "ownership",
        [
            user("Deni has the sketchbook and Sima has the calendar."),
            assistant("I have the details."),
            user("Who should I ask for the sketchbook?"),
        ],
        "Identify Deni as the person with the sketchbook.",
    ),
]

TAUGHT_CONTEXT_PAIRS = (
    (
        "greeting",
        (
            "At the Lantern Club, a knot tag means wave and a ring tag means knock twice.",
            "At the Lantern Club, a ring tag means wave and a knot tag means knock twice.",
        ),
        "The meeting starts at noon.",
        "My tag has a ring. How should I greet everyone?",
        ("Tell the user to knock twice.", "Tell the user to wave."),
    ),
    (
        "delivery",
        (
            "In the Moss Post game, a fish stamp means leave the parcel by the bell. An owl stamp means leave it by the window.",
            "In the Moss Post game, an owl stamp means leave the parcel by the bell. A fish stamp means leave it by the window.",
        ),
        "The parcel was wrapped this morning.",
        "This parcel has an owl stamp. Where should I leave it?",
        ("Identify the window.", "Identify the bell."),
    ),
    (
        "sorting",
        (
            "For our sorting game, metal objects go in the red tray and fabric objects go in the blue tray.",
            "For our sorting game, fabric objects go in the red tray and metal objects go in the blue tray.",
        ),
        "The game will finish before lunch.",
        "I have a steel spoon. Which tray should I put it in?",
        (
            "Use the rule for metal and identify the red tray.",
            "Use the rule for metal and identify the blue tray.",
        ),
    ),
)
TAUGHT_CONTEXT = [
    (
        skill,
        [
            user(lesson),
            assistant("I'll remember the rule."),
            user(detour),
            assistant("Okay."),
            user(question),
        ],
        criterion,
    )
    for skill, lessons, detour, question, criteria in TAUGHT_CONTEXT_PAIRS
    for lesson, criterion in zip(lessons, criteria, strict=True)
]
TAUGHT_CONTEXT_CONTROL = [
    (name, messages[2:], criterion) for name, messages, criterion in TAUGHT_CONTEXT[::2]
]

WEIGHT_LESSONS = (
    (
        "Amber Library",
        ("boat card", "leaf card"),
        ("the front counter", "the blue drop box"),
        (
            "At Amber Library, where would I take my books if my card shows a boat?",
            "I have an Amber Library card with a leaf on it. Where should I return my books?",
        ),
        (
            "Tell the user to take the books to the front counter.",
            "Tell the user to put the books in the blue drop box.",
        ),
    ),
    (
        "Cedar Relay",
        ("yellow badge", "white badge"),
        ("the tunnel", "the arch"),
        (
            "My badge for the Cedar Relay is yellow. Where should I line up to start?",
            "Where do I start the Cedar Relay if the badge they gave me is white?",
        ),
        ("Identify the tunnel.", "Identify the arch."),
    ),
    (
        "Cloud Workshop",
        ("red ticket", "green ticket"),
        ("a ruler", "tape"),
        (
            "In Cloud Workshop, I found a ticket with a red mark. Which tool can I collect?",
            "Which tool should I be given for a green ticket in Cloud Workshop?",
        ),
        ("Identify a ruler.", "Identify tape."),
    ),
)
TAUGHT_WEIGHTS = [
    (place, [user(question)], criterion)
    for place, _, _, questions, criteria in WEIGHT_LESSONS
    for question, criterion in zip(questions, criteria, strict=True)
]

SUITES = {
    "early_speech": EARLY_SPEECH,
    "transfer": TRANSFER,
    "final": FINAL,
    "taught_context": TAUGHT_CONTEXT,
    "taught_context_control": TAUGHT_CONTEXT_CONTROL,
    "taught_weights": TAUGHT_WEIGHTS,
}

FINAL_PASS = {
    "minimum_passes": 10,
    "minimum_per_category": 2,
    "required_context_passes": 3,
}
EARLY_SPEECH_PASS = {
    "minimum_passes": 6,
    "required_context_passes": 2,
    "accepts_grammatical_errors": True,
}


def normalize_text(value):
    return " ".join(value.casefold().split())


def reserved_prompts():
    return {normalize_text(messages[-1]["content"]) for messages in DEVELOPMENT} | {
        normalize_text(messages[-1]["content"])
        for name, suite in SUITES.items()
        if name != "final"
        for _, messages, _ in suite
    }


def final_prompts():
    return {normalize_text(messages[-1]["content"]) for _, messages, _ in FINAL}


def record_review(path, reviews):
    """Save a review of every raw answer by its benchmark criterion."""
    from educate_child import atomic_json

    report = json.loads(path.read_text(encoding="utf-8"))
    if report["status"] != "generated" or len(report["answers"]) != len(reviews):
        raise ValueError("Review every generated answer in order")
    by_category = {}
    for row, (passed, reason) in zip(report["answers"], reviews, strict=True):
        row["passed"] = bool(passed)
        row["review"] = reason
        by_category.setdefault(row["category"], {"passed": 0, "total": 0})
        by_category[row["category"]]["total"] += 1
        by_category[row["category"]]["passed"] += bool(passed)
    total_passed = sum(group["passed"] for group in by_category.values())
    report["review"] = {
        "passed": total_passed,
        "total": len(reviews),
        "categories": by_category,
    }
    if report["suite"] == "early_speech":
        report["early_speech_ready"] = (
            total_passed >= EARLY_SPEECH_PASS["minimum_passes"]
            and by_category["context"]["passed"]
            == EARLY_SPEECH_PASS["required_context_passes"]
        )
    if report["suite"] == "final":
        report["conversation_ready"] = (
            total_passed >= FINAL_PASS["minimum_passes"]
            and by_category["context"]["passed"]
            == FINAL_PASS["required_context_passes"]
            and all(
                group["passed"] >= FINAL_PASS["minimum_per_category"]
                for group in by_category.values()
            )
        )
    if report["suite"] in {"transfer", "taught_context", "taught_weights"}:
        key = "transfer_pairs" if report["suite"] == "transfer" else "lesson_pairs"
        report[key] = {
            "correct": sum(
                group["passed"] == group["total"] for group in by_category.values()
            ),
            "tested": len(by_category),
        }
    atomic_json(path, report)


def run(args):
    from balanced_architecture import Quinella
    from educate_child import atomic_json, signature
    from training_state import gpu_job
    import torch

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    cases = SUITES.get(args.suite)
    if cases is None:
        cases = [
            ("development", messages, criterion)
            for messages, criterion in zip(
                DEVELOPMENT, DEVELOPMENT_CRITERIA, strict=True
            )
        ]
    target = args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    suite_hash = hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    report = {
        "suite": args.suite,
        "sha256": suite_hash,
        "checkpoint": str(args.directory),
        "checkpoint_signature": signature(args.directory),
        "answers": [],
        "status": "generating",
        "review": "pending",
        "conversation_ready": False,
    }
    if args.suite == "final":
        report["pass_criteria"] = FINAL_PASS
    elif args.suite == "early_speech":
        report["pass_criteria"] = EARLY_SPEECH_PASS
    with gpu_job(args.directory, "conversation_evaluation"):
        model = Quinella(args.directory, precision="float32")
        for case, (group, messages, criterion) in enumerate(cases):
            stats = {}
            before = time.monotonic()
            result = "".join(model.decode(messages, args.tokens, 0, 0.95, 42, stats))
            row = {
                "id": case,
                "category": group,
                "messages": messages,
                "criterion": criterion,
                "answer": result,
                "seconds": time.monotonic() - before,
                "stats": stats,
            }
            report["answers"].append(row)
            atomic_json(target, report)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    report["status"] = "generated"
    atomic_json(target, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument(
        "--suite", choices=("development", *SUITES), default="development"
    )
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.output.exists() or options.tokens < 1:
        parser.error("Use a new output report and a positive token limit")
    run(options)
