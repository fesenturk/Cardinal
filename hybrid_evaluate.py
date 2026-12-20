"""Benchmark both parents and the classical and quantum hybrids."""

from dataclasses import asdict
import math
import statistics
import time

import numpy as np

from breed import require, write_json
from hybrid_fusion import Setting


CODES = "ABCD"
DEVELOPMENT = (
    (
        "A store takes 20 percent off $85 and then charges $3 shipping. What is the total?",
        ("$68", "$71", "$74", "$82"),
        "B",
    ),
    (
        "A square has area 49 square centimeters. What is its perimeter?",
        ("14 cm", "21 cm", "28 cm", "49 cm"),
        "C",
    ),
    (
        "In Python, which value does len({1, 1, 2, 4}) return?",
        ("3", "2", "4", "1"),
        "A",
    ),
    (
        "All rovins are tals. No tals are demms. Which statement must be true?",
        (
            "All demms are rovins",
            "Some rovins are demms",
            "There are no tals",
            "No rovins are demms",
        ),
        "D",
    ),
    (
        "Which event normally occurs first when water boils at one atmosphere?",
        (
            "Water molecules split into atoms",
            "Vapor bubbles become stable in the liquid",
            "Ice crystals form",
            "The water loses all its mass",
        ),
        "B",
    ),
    (
        "Which sentence preserves the meaning of 'Only Lina finished the puzzle'?",
        (
            "Lina finished only the puzzle",
            "Lina and someone else finished",
            "Lina finished and nobody else did",
            "Nobody, including Lina, finished",
        ),
        "C",
    ),
    (
        "A fair six-sided die is rolled twice. What is the probability both rolls show six?",
        ("1/36", "1/12", "1/6", "1/3"),
        "A",
    ),
    (
        "A list of 16 sorted items is searched by repeatedly halving the range. Which technique is this?",
        ("Insertion sort", "Depth-first traversal", "Linear search", "Binary search"),
        "D",
    ),
    (
        "What is the effect of appending line breaks inside a CSV field already enclosed in quotes?",
        (
            "Every CSV parser discards it",
            "A conforming parser can retain it inside the field",
            "The field always becomes an empty value",
            "It becomes an extra column",
        ),
        "B",
    ),
    (
        "Mira is older than Ceren. Ceren is older than Derya. Who is youngest?",
        ("Mira", "Ceren", "Derya", "Insufficient information"),
        "C",
    ),
    (
        "Which substance is a gas at ordinary room temperature and pressure?",
        ("Nitrogen", "Sodium chloride", "Iron", "Olive oil"),
        "A",
    ),
    (
        "A script must stop after two failures in a row. What state is sufficient to track failures?",
        (
            "A count of all successful runs",
            "The total number of files",
            "A sorted list of timestamps",
            "A consecutive failure counter reset on success",
        ),
        "D",
    ),
)
HELD_OUT = (
    (
        "A tank is one-third full. Adding 24 liters makes it three-fifths full. What is its capacity?",
        ("72 L", "60 L", "80 L", "90 L"),
        "D",
    ),
    (
        "Four red, three blue, and one green bead are in a bag. Two are drawn without replacement. What is the probability of red followed by blue?",
        ("3/14", "3/16", "1/4", "3/7"),
        "A",
    ),
    (
        "A 12-person team averages 78 points and an 8-person team averages 88. What is the overall average?",
        ("83", "81.5", "82", "84"),
        "C",
    ),
    (
        "A library owns 180 books. Two-fifths are science books and one-sixth of the science books are missing. How many science books remain?",
        ("48", "60", "66", "72"),
        "B",
    ),
    (
        "A bus drives 40 km at 40 km/h and the next 40 km at 80 km/h. What is its average speed?",
        ("60 km/h", "55 km/h", "48 km/h", "53.33 km/h"),
        "D",
    ),
    (
        "The arithmetic mean of 7, 11, x, and 18 is 12. What is x?",
        ("12", "10", "14", "18"),
        "A",
    ),
    (
        "If two Boolean values differ, which operator returns true for exactly that case?",
        ("AND", "OR", "XOR", "XNOR"),
        "C",
    ),
    (
        "A Python function uses an empty list as a default parameter. What happens when repeated calls append to the default list?",
        (
            "Each call gets a new list",
            "Calls can share the same list",
            "The argument becomes an immutable tuple",
            "Python raises a syntax error",
        ),
        "B",
    ),
    (
        "In SQL, a table has five rows and `quantity` is NULL in two of them. What does `COUNT(quantity)` return?",
        ("5", "2", "0", "3"),
        "D",
    ),
    (
        "Which data structure matches a last-in, first-out process?",
        ("Stack", "Queue", "Set", "Min-heap"),
        "A",
    ),
    (
        "Without importing a module, what is the result of 37 % 5 in Python?",
        ("5", "7", "2", "0"),
        "C",
    ),
    (
        "Which change can prevent two threads from updating one integer concurrently?",
        (
            "Use different local names for the integer",
            "Use a shared lock for the update",
            "Place the integer in a document",
            "Add an unrelated sleep",
        ),
        "B",
    ),
    (
        "All velars are wils. At least one velar exists. Which statement follows?",
        (
            "All wils are velars",
            "No wils are velars",
            "There are more velars than wils",
            "Some wils are velars",
        ),
        "D",
    ),
    (
        "A clock runs five minutes fast every hour. After six real hours, how far ahead is it?",
        ("30 minutes", "5 minutes", "11 minutes", "35 minutes"),
        "A",
    ),
    (
        "Ivo and Mira both arrived before Lale. Ivo arrived after Mira. Who arrived first?",
        ("Ivo", "Lale", "Mira", "Indeterminate"),
        "C",
    ),
    (
        "A ticket is accepted exactly when its stamp is blue or green. A ticket is rejected. What stamp could it have?",
        (
            "A blue stamp",
            "A red stamp",
            "A green stamp",
            "A green stamp typed in lowercase",
        ),
        "B",
    ),
    (
        "What primarily explains why a metal spoon and a wooden spoon at the same temperature can feel different by touch?",
        (
            "Color",
            "Size of atoms",
            "Different ambient temperatures",
            "Different thermal conductivities",
        ),
        "D",
    ),
    (
        "What quantity is conserved in a closed system during an ordinary chemical reaction?",
        (
            "Total mass to ordinary chemical precision",
            "Total number of molecules",
            "Volume of each component",
            "Temperature at every moment",
        ),
        "A",
    ),
    (
        "Which phrase best translates the Turkish sentence 'Kapı açık ama pencere kapalı'?",
        (
            "The door and window are open",
            "The window is open but the door is closed",
            "The door is open but the window is closed",
            "The door is closed but the light is on",
        ),
        "C",
    ),
    (
        "In 'Despite the forecast, we walked to the station,' which event happened?",
        (
            "Someone missed a train",
            "We walked to the station",
            "It rained",
            "The station was closed",
        ),
        "B",
    ),
    (
        "Which pair of numbers is sorted in lexicographic order as strings but not in numerical order?",
        ("12, 13", "21, 99", "4, 40", "10, 2"),
        "D",
    ),
    (
        "Which observation best supports the conclusion that a test is repeatable?",
        (
            "Repeated trials under the same conditions give similar results",
            "One trial gave an impressive result",
            "The test has a long name",
            "Two different tests have opposite results",
        ),
        "A",
    ),
    (
        "A diagram uses 3 cm to represent 12 meters. How many meters does 8 cm represent?",
        ("20", "24", "32", "36"),
        "C",
    ),
    (
        "Which sentence asks for confirmation that an event already happened?",
        (
            "Will the package arrive?",
            "Has the package arrived?",
            "Send the package tomorrow",
            "The package might arrive.",
        ),
        "B",
    ),
)
DEMO_PROMPTS = (
    "In one sentence of at most 25 words, explain why a metal spoon feels colder than a wooden spoon at the same temperature.",
    "In two sentences under 35 words total, explain why there can be two correct routes through a maze. Include an example.",
)


def answer_tokens(decoder):
    mapping = []
    for code in CODES:
        variants = decoder.tokens(code.encode(), special=False) + decoder.tokens(
            f" {code}".encode(), special=False
        )
        matches = sorted(
            set(
                token
                for token in variants
                if decoder.bytes(token).strip() == code.encode()
            )
        )
        require(matches, f"No single-token answer representation for {code}")
        mapping.append(matches)
    return mapping


def logsum(values):
    top = np.max(values)
    return float(top + np.log(np.sum(np.exp(values - top))))


def record(decoder, logits, mapping, expected, baseline=None):
    require(bool(np.isfinite(logits).all()), "Model returned non-finite logits")
    alternatives = np.array([logsum(logits[ids]) for ids in mapping], dtype=np.float64)
    native = (
        decoder.bytes(int(np.argmax(logits))).decode("utf-8", errors="replace").strip()
    )
    chosen = CODES[int(np.argmax(alternatives))]
    return {
        "expected": expected,
        "choice": chosen,
        "native_first_token": native,
        "choice_correct": chosen == expected,
        "native_correct": native == expected,
        "correct_choice_log_probability": float(
            alternatives[CODES.index(expected)] - logsum(alternatives)
        ),
        "maximum_qwen_logit_change": float(np.max(np.abs(logits - baseline)))
        if baseline is not None
        else None,
    }


def summary(rows):
    changes = [
        row["maximum_qwen_logit_change"]
        for row in rows
        if row["maximum_qwen_logit_change"] is not None
    ]
    return {
        "examples": len(rows),
        "choice_correct": sum(row["choice_correct"] for row in rows),
        "native_correct": sum(row["native_correct"] for row in rows),
        "mean_correct_choice_log_probability": statistics.mean(
            row["correct_choice_log_probability"] for row in rows
        ),
        "median_maximum_qwen_logit_change": statistics.median(changes)
        if changes
        else None,
    }


def compare(child, cases, settings, results_file):
    q_map = answer_tokens(child.qwen)
    g_map = answer_tokens(child.gemma)
    all_cases = []
    checks = {}
    for i, (question, options, expected) in enumerate(cases, 1):
        options_text = "\n".join(
            f"{code}. {option}" for code, option in zip(CODES, options, strict=True)
        )
        prompt = f"{question}\n{options_text}\nReply with exactly the letter of the correct answer."
        q_tokens, g_prompt = child.input_tokens(prompt)
        child.qwen.reset()
        q_logits, q_states = child.qwen.prefill(q_tokens, capture=True)
        child.gemma.reset()
        g_logits, g_reference = child.gemma.prefill(
            child.gemma.tokens(g_prompt), capture=not checks
        )
        results = {
            "qwen": record(child.qwen, q_logits, q_map, expected),
            "gemma": record(child.gemma, g_logits, g_map, expected),
        }
        if not checks:
            zero, _, _ = child.start(
                q_tokens, g_prompt, q_states, Setting("classical", 0.0)
            )
            plain, plain_q, _ = child.start(
                q_tokens, g_prompt, q_states, Setting("classical", 0.04)
            )
            plain_g = child.gemma.state
            neutral, _, _ = child.start(
                q_tokens, g_prompt, q_states, Setting("quantum", 0.04, math.pi / 2)
            )
            coherent, _, _ = child.start(
                q_tokens, g_prompt, q_states, Setting("quantum", 0.04)
            )
            tests = {
                "zero_bridge_max_logit_difference": float(
                    np.max(np.abs(zero - q_logits))
                ),
                "neutral_phase_max_logit_difference": float(
                    np.max(np.abs(neutral - plain))
                ),
            }
            require(max(tests.values()) < 1e-5, f"Unexpected control drift: {tests}")
            checks.update(tests)
            checks["coherent_phase_max_logit_difference_from_classical"] = float(
                np.max(np.abs(coherent - plain))
            )
            checks["qwen_blocks_changed_by_fusion"] = sum(
                not np.array_equal(plain_q[i], q_states[i]) for i in plain_q
            )
            checks["gemma_blocks_changed_by_fusion"] = sum(
                not np.array_equal(plain_g[i], g_reference[i]) for i in plain_g
            )
        for name, setting in settings.items():
            fused, _, _ = child.start(q_tokens, g_prompt, q_states, setting)
            results[name] = record(
                child.qwen, fused, q_map, expected, baseline=q_logits
            )
        all_cases.append({"prompt": prompt, "models": results})
        write_json(
            results_file,
            {
                "cases": all_cases,
                "controls": checks,
                "settings": {
                    name: asdict(setting) for name, setting in settings.items()
                },
            },
        )
        if i % 4 == 0 or i == len(cases):
            print(f"{results_file.stem} {i}/{len(cases)}", flush=True)
    keys = all_cases[0]["models"]
    return {key: summary([item["models"][key] for item in all_cases]) for key in keys}


def evaluate(child):
    from hybrid import WORK

    variants = {
        f"{method} {gain}": Setting(method, gain)
        for method in ("classical", "quantum")
        for gain in (0.01, 0.04, 0.1)
    }
    variants["quantum 0.04 destructive phase"] = Setting("quantum", 0.04, math.pi)
    development = compare(child, DEVELOPMENT, variants, WORK / "development.json")
    write_json(WORK / "development-scores.json", development)
    choices = {}
    flags = {}
    for method in ("classical", "quantum"):

        def ranking(name):
            row = development[name]
            return (
                row["native_correct"],
                row["choice_correct"],
                row["mean_correct_choice_log_probability"],
                -variants[name].strength,
            )

        options = [
            name for name, setting in variants.items() if setting.method == method
        ]
        eligible = [
            name
            for name in options
            if all(
                development[name][key] >= development["qwen"][key] - 1
                for key in ("choice_correct", "native_correct")
            )
        ]
        chosen = max(eligible or options, key=ranking)
        choices[method] = variants[chosen]
        flags[method] = chosen in eligible
    selection = {method: asdict(setting) for method, setting in choices.items()} | {
        "selected_on": "development",
        "within_one_answer_of_qwen_on_development": flags,
    }
    write_json(WORK / "selection.json", selection)
    print(f"Development selected {choices}", flush=True)
    held_out = compare(child, HELD_OUT, choices, WORK / "held-out.json")
    write_json(WORK / "held-out-scores.json", held_out)
    selection["within_one_answer_of_qwen_on_holdout"] = {
        method: all(
            held_out[method][key] >= held_out["qwen"][key] - 1
            for key in ("choice_correct", "native_correct")
        )
        for method in choices
    }
    write_json(WORK / "selection.json", selection)

    demos = []
    for (method, setting), prompt in zip(choices.items(), DEMO_PROMPTS, strict=True):
        started = time.monotonic()
        output = child.generate(prompt, setting, max_tokens=128)
        demos.append(
            {
                "method": method,
                "setting": asdict(setting),
                "prompt": prompt,
                "output": output,
                "seconds": time.monotonic() - started,
            }
        )
        print(f"{method} output\n{output}", flush=True)
        write_json(WORK / "child-outputs.json", demos)
