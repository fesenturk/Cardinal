"""Render the public research report from the frozen release and reviewed results."""

import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


ROOT = Path("artifacts/cardinal-rebuild")
EVAL = ROOT / "evaluation-release"
OUT = Path("output/pdf/Cardinal-Research-Report.pdf")
W, H = A4
INK = "#152932"
SUB = "#435C65"
TEAL = "#00766E"
GOLD = "#AE5B2C"
LINE = "#CCE0DE"
PALE = "#EAF4F1"


def get(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def register():
    for face, font in (
        ("Body", "segoeui.ttf"),
        ("Bold", "segoeuib.ttf"),
        ("Code", "consola.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(face, str(Path("C:/Windows/Fonts") / font)))


def txt(c, x, y, s, size=11, font="Body", color=INK):
    c.setFillColor(colors.HexColor(color))
    c.setFont(font, size)
    c.drawString(x, y, s)


def para(c, x, top, width, s, size=10.5, leading=15, color=INK, font="Body"):
    style = ParagraphStyle(
        "p",
        fontName=font,
        fontSize=size,
        leading=leading,
        textColor=colors.HexColor(color),
    )
    p = Paragraph(s, style)
    _, ht = p.wrap(width, H)
    p.drawOn(c, x, top - ht)
    return top - ht


def page(c, n, title):
    c.setFillColor(colors.white)
    c.rect(0, 0, W, H, fill=1, stroke=0)
    txt(c, 44, H - 38, "CARDINAL   /   MACHINE LEARNING RESEARCH", 8, "Bold", TEAL)
    c.setStrokeColor(colors.HexColor(LINE))
    c.line(44, H - 50, W - 44, H - 50)
    if title:
        txt(c, 44, H - 94, title, 25, "Bold")
    c.line(44, 45, W - 44, 45)
    txt(
        c,
        44,
        29,
        "Independent local text model   |   JET   |   17–18 November 2026",
        8,
        "Body",
        SUB,
    )
    txt(c, W - 65, 29, f"{n} / 5", 8, "Bold", TEAL)


def label(c, y, s):
    txt(c, 44, y, s.upper(), 8, "Bold", TEAL)


def main():
    register()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    f = get(EVAL / "final.json")
    fresh = get(EVAL / "fresh.json")
    blind = get(EVAL / "blind.json")
    chat = get(ROOT / "evaluation-chat/final.json")
    summary = get(ROOT / "release-summary.json")
    ident = get(ROOT / "evaluation/conversational-identity.json")["rows"]
    conf = get("artifacts/cardinal-release/config.json")
    train = get("artifacts/cardinal-release/grounding-fit.json")
    coupling = get(ROOT / "alignment/validation.json")
    integrity = get(ROOT / "release-integrity.json")
    audit = get(ROOT / "release-ablation.json")
    c = canvas.Canvas(str(OUT), pagesize=A4, pageCompression=1)
    c.setTitle("Cardinal | Cross-architecture language model fusion")
    c.setAuthor("Cardinal research project")
    page(c, 1, None)
    txt(c, 44, H - 117, "Cardinal", 44, "Bold")
    txt(
        c,
        46,
        H - 148,
        "Can two different language models share a decoder?",
        17,
        "Body",
        SUB,
    )
    y = para(
        c,
        46,
        H - 174,
        W - 92,
        "A local PyTorch experiment fused the Qwen 27B and Gemma 26B text computations. The first conversational release, Cardinal-D, has a joint vocabulary, one output distribution and eight stages where both sources exchange features. Page 5 follows Cardinal-M into a persistent courtyard.",
        12,
        18,
    )
    y -= 21
    c.setFillColor(colors.HexColor(PALE))
    c.roundRect(44, y - 64, W - 88, 64, 8, fill=1, stroke=0)
    for x, big, caption in (
        (58, f"{conf['parameters'] / 1e9:.2f}B", "exported parameter count"),
        (233, f"{f['review']['passed']} / 12", "raw conversation"),
        (405, f"{chat['review']['passed']} / 12", "configured chat"),
    ):
        txt(c, x, y - 29, big, 22, "Bold", TEAL)
        txt(c, x, y - 48, caption, 8.5, "Body", SUB)
    y -= 96
    label(c, y, "Two fresh chats, no system message")
    for r in ident:
        y = para(
            c,
            45,
            y - 13,
            W - 90,
            escape(r["messages"][0]["content"]),
            11,
            15,
            font="Bold",
        )
        y = para(c, 45, y - 5, W - 90, escape(r["answer"]), 11, 16, color=SUB) - 13
    y -= 7
    label(c, y, "What changed")
    y = para(
        c,
        45,
        y - 14,
        W - 90,
        "Before post-training, Cardinal attributed itself to Google and called itself Gemma 4. Equal-amplitude mixing preserved that association. Counterfactual training subsequently taught the child to express uncertainty when a release record was missing.",
        10.6,
        15,
    )
    y = para(
        c,
        45,
        y - 10,
        W - 90,
        "The two replies above are raw greedy generations. The training data included other questions about provenance and generic uncertainty answers. A model can learn this behavior while retaining factual knowledge about its sources.",
        10.6,
        15,
    )
    y = para(
        c,
        45,
        y - 10,
        W - 90,
        f"The predefined conversation threshold requires at least 10 of 12 tasks, two passes per category, and all three context tasks. The configured chat {'met' if chat['conversation_ready'] else 'fell short of'} this threshold. Both settings used identical weights and the same token budget. See page 3 for each task.",
        10.6,
        15,
    )
    c.showPage()

    page(c, 2, "How the fusion was built")
    y = para(
        c,
        44,
        H - 116,
        W - 88,
        "Qwen contributes recurrent delta-rule memory, gated grouped-query attention and dense feed-forward layers. Gemma contributes local/global attention, learned normalizations, a dense shared branch and routed experts. Cardinal retains heterogeneous operators and joins their residual streams at eight depths.",
        10.6,
        15,
    )
    y = para(
        c,
        44,
        y - 12,
        W - 88,
        "Aligned positions came from 128 training conversations and 32 separate validation conversations. PyTorch PCA whitened each stream and singular-value decomposition aligned 192 features at each depth. Both parents enter the symmetric port with the same amplitude.",
        10.6,
        15,
    )
    y -= 19
    c.setFillColor(colors.HexColor(PALE))
    c.roundRect(44, y - 48, W - 88, 48, 6, fill=1, stroke=0)
    txt(c, 56, y - 19, "cross = z_q.T @ z_g / (n - 1)", 10.5, "Code")
    txt(c, 56, y - 35, "shared = (a_q + a_g) / torch.sqrt(2 * (1 + rho))", 10.5, "Code")
    y -= 75
    label(c, y, "Median feature correlation on held-out conversations")
    top = y - 15
    bottom = top - 102
    left = 77
    right = W - 57
    for n in (0, 0.25, 0.5, 0.75, 1):
        yy = bottom + n * (top - bottom)
        c.setStrokeColor(colors.HexColor(LINE))
        c.line(left, yy, right, yy)
        txt(c, 45, yy - 3, f"{n:.2f}", 8, "Body", SUB)
    pts = []
    for i in range(8):
        value = coupling[str(i)]["validation"]["median_pair_correlation"]
        x = left + i * (right - left) / 7
        yy = bottom + value * (top - bottom)
        pts.append((x, yy))
        txt(c, x - 2, bottom - 15, str(i + 1), 8, "Body", SUB)
    c.setStrokeColor(colors.HexColor(TEAL))
    c.setLineWidth(2.3)
    for a, b in zip(pts, pts[1:]):
        c.line(*a, *b)
    c.setFillColor(colors.HexColor(TEAL))
    for x, yy in pts:
        c.circle(x, yy, 3, fill=1, stroke=0)
    txt(c, left, bottom - 31, "Fusion stage from input to output", 8.5, "Body", SUB)
    y = bottom - 59
    label(c, y, "Inside the checkpoint")
    y = para(
        c,
        44,
        y - 12,
        W - 88,
        "Across 791 projection tensors, block-scale transport used a geometric midpoint of the two measured amplitude distributions. It processed 48.8448 billion represented weights. The joint input and readout tables use both parent vocabularies. Operations with different roles keep their native structure.",
        10.6,
        15,
    )
    y = para(
        c,
        44,
        y - 10,
        W - 88,
        "The method uses classical GPU arithmetic inspired by symmetric and antisymmetric amplitudes. Equal coefficients specify a calculation. Individual facts, writing habits and self-reports can still favor one source.",
        10.6,
        15,
    )
    y = para(
        c,
        44,
        y - 10,
        W - 88,
        "Prior work informed the feature matching and reconstruction objective. <link href='https://openaccess.thecvf.com/content/CVPR2025/html/Nasery_PLeaS_-_Merging_Models_with_Permutations_and_Least_Squares_CVPR_2025_paper.html' color='#00766E'>Nasery et al., PLeaS, CVPR 2025</link>.",
        9,
        13,
    )
    c.showPage()

    page(c, 3, "Open conversation results")
    y = para(
        c,
        44,
        H - 116,
        W - 88,
        f"Both conditions used the same frozen weights and {f['token_budget']}-token budget. Raw decoding had no system message. The Open WebUI profile asks for a direct reply in the requested format and checks UTF-8 and short token cycles. Review used the original rubric.",
        10.5,
        15,
    )
    y -= 19
    desc = (
        "Learning a new board game",
        "Congratulating a friend",
        "Joining a community garden",
        "Returning Melis's chair",
        "Station before sunrise",
        "Polite request for pictures",
        "Why a folded towel dries slowly",
        "Usable chair arithmetic",
        "Borrowing versus buying",
        "Updated lesson time",
        "Camera's new location",
        "Changing an invitation",
    )
    for row, served, name in zip(f["answers"], chat["answers"], desc, strict=True):
        c.setStrokeColor(colors.HexColor(LINE))
        c.setLineWidth(0.55)
        c.line(44, y + 1, W - 44, y + 1)
        txt(c, 45, y - 13, f"{row['id'] + 1:02d}", 8.5, "Body", SUB)
        txt(c, 68, y - 13, name, 9.3, "Bold")
        txt(
            c,
            403,
            y - 13,
            "Raw " + ("pass" if row["passed"] else "miss"),
            8.8,
            "Bold",
            TEAL if row["passed"] else GOLD,
        )
        txt(
            c,
            473,
            y - 13,
            "Chat " + ("pass" if served["passed"] else "miss"),
            8.8,
            "Bold",
            TEAL if served["passed"] else GOLD,
        )
        y = (
            para(c, 68, y - 18, W - 126, escape(served["review"]), 8.6, 11, color=SUB)
            - 9
        )
    y -= 9
    label(c, y, "Conversation and identity measure different things")
    y = para(
        c,
        44,
        y - 13,
        W - 88,
        f"With raw decoding, separate fresh prompts scored {fresh['review']['passed']}/{len(fresh['answers'])}. The identity, third-party knowledge and supplied-label controls scored {blind['review']['passed']}/{len(blind['answers'])}. The style comparison was made after verbose raw replies reached the cap. Complete replies appear in the answer ledger.",
        10.3,
        14,
    )
    y = para(
        c,
        44,
        y - 8,
        W - 88,
        f"Across the {summary['raw_count']} raw release responses in these three suites, {summary['utf8_replacements']} contained a replacement character and {summary['would_redirect']} would trigger the serving decoder's byte or short-cycle check. Human review is still necessary to assess meaning.",
        9.5,
        13,
        color=SUB,
    )
    c.showPage()

    page(c, 4, "Verification and limits")
    y = H - 124
    label(c, y, "Independent PyTorch checks")
    tv = [r["coupling_total_variation"] for r in audit["probes"]]
    for title, body in (
        (
            "Native operator ports",
            "Eight prompts were traced in the original native engine. On four representative blocks, PyTorch reproduced complete residual outputs to about 0.4-1.4% relative error. Incremental versus prefill errors were below 3 x 10^-7 on the tested sequences.",
        ),
        (
            "Packed inference",
            f"Custom CUDA kernels decode five packed GGML formats and accumulate products in FP32. The largest sampled matrix-vector relative error against the independent dequantizer was {max(v['relative_matvec_error'] for v in integrity['kernel_reference'].values()):.2e}. Reversing the two aligned feature streams changed the result by {integrity['swap_error']:.1f} in the symmetry check.",
        ),
        (
            "Causal contribution",
            f"Disabling the eight internal couplings changed the next-token distribution by {min(tv):.4f} to {max(tv):.4f} total variation across four prompts. The standalone audit blocked parent-file and network access and recorded the answer {audit['standalone_answer']!r} to eight minus five.",
        ),
        (
            "Behavioral post-training",
            f"PyTorch optimized the shared readout on {train['train_conversations']} training conversations. On {train['heldout_conversations']} held-out conversations, supervised cross-entropy changed from {train['validation_ce_before']:.2f} to {train['validation_ce_after']:.2f}. Held-out replay KL was {train['validation_replay_kl']:.3f} nats. This measures response behavior and gives no certificate of erased training knowledge.",
        ),
        (
            "Scope",
            "The release serves text with a 1,024-token context. The image projectors, auxiliary draft models and Qwen's next-token-prediction block are outside this release. The standalone package requires its own loader and CUDA PyTorch on JET. It has no parent inference service dependency.",
        ),
    ):
        y = para(c, 44, y - 10, W - 88, title, 11.5, 15, font="Bold")
        y = para(c, 44, y - 3, W - 88, escape(body), 10.2, 14) - 8
    y -= 7
    label(c, y, "Research context")
    y = para(
        c,
        44,
        y - 13,
        W - 88,
        "Feature-space erasure and counterfactual supervision informed separate ablations. Published results describe different models and tasks. <link href='https://proceedings.neurips.cc/paper_files/paper/2023/hash/d066d21c619d0a78c5b557fa3291a8f4-Abstract-Conference.html' color='#00766E'>Belrose et al., LEACE</link>. <link href='https://arxiv.org/abs/2310.02238' color='#00766E'>Eldan and Russinovich, approximate unlearning</link>.",
        9.2,
        13,
    )
    c.showPage()

    page(c, 5, "Cardinal-M in the courtyard")
    from cardinal_publish_variants import visits

    scene = visits()
    motor = get("artifacts/cardinal-world/motor-audit.json")
    mfit = get("artifacts/cardinal-m/grounding-fit.json")
    mchat = get(ROOT / "evaluation-m-chat/final.json")
    ui = get(ROOT / "webui-variants.json")
    y = para(
        c,
        44,
        H - 115,
        W - 88,
        f"Cardinal-M starts from Cardinal-D. A separate PyTorch fit updated {mfit['changed_output_rows']} rows of its output matrix. On {mfit['heldout_conversations']} validation conversations, cross-entropy fell from {mfit['validation_ce_before']:.2f} to {mfit['validation_ce_after']:.2f}. M scored {mchat['review']['passed']}/12 in configured conversation and retained all three context updates. It made an arithmetic error and repeated itself in a book analogy.",
        10.7,
        15,
    )
    y -= 19
    label(c, y, "What the installed M said")
    for idx in (1, 2, 4):
        row = ui["answers"][idx]
        y = para(c, 44, y - 9, W - 88, escape(row["question"]), 10.5, 14, font="Bold")
        y = para(c, 44, y - 2, W - 88, escape(row["answer"]), 10.5, 14, color=SUB) - 3
    y = (
        para(
            c,
            44,
            y - 9,
            W - 88,
            "Forced to choose between human and software, M selected “human.” The earlier reference to a deployment also survived. These measurements concern generated speech. They cannot establish permanent forgetting or a subjective belief.",
            9.9,
            14,
        )
        - 19
    )
    label(c, y, "A visit with a body and a memory")
    for idx in (0, 3):
        event = scene[idx]
        y = para(c, 44, y - 10, W - 88, escape(event["heard"]), 10.3, 14, font="Bold")
        y = (
            para(c, 44, y - 2, W - 88, escape(event["generated"]), 10.3, 14, color=SUB)
            - 2
        )
    y = para(
        c,
        44,
        y - 10,
        W - 88,
        f"The resident proposed and executed {scene[1]['executed']!r} at the fountain. The second dialogue sample followed a state save and reload. An earlier pilot had simply waited and declined Mara's invitation. The updated interface gave the resident its physical capabilities and put the observations alongside the dialogue.",
        10.2,
        14,
    )
    y -= 19
    label(c, y, "What the neural circuit contributed")
    means = [
        sum(s[k]["mean_bodily_burden"] for s in motor["seeds"]) / len(motor["seeds"])
        for k in ("intent_only", "learned_motor")
    ]
    y = para(
        c,
        44,
        y - 11,
        W - 88,
        f"Ten populations of 25 recurrent rate units represent bodily and sensory signals. A motor readout learned from {motor['training_transitions']:,} transitions and was tested on {motor['validation_transitions']:,} separate transitions. Across five paired 36-turn trials, mean bodily burden was {means[0]:.3f} under direct execution of scripted intentions and {means[1]:.3f} with the learned motor circuit. This comparison isolates the circuit; it uses no generated language.",
        10.2,
        14,
    )
    y = para(
        c,
        44,
        y - 9,
        W - 88,
        "The 16 × 16 world supplies a local view, rain, temperature, water, food and rest. Body, rate activity, learned values and memories persist. The circuit is a small functional model. Human neuroanatomy, consciousness and lifelong language-weight learning were outside the measurements.",
        9.6,
        13,
        color=SUB,
    )
    c.showPage()
    c.save()


if __name__ == "__main__":
    main()
