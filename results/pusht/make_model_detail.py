"""Draws results/pusht/model_detail.html: the 7x7 joint model layer by layer. Sizes are those of checkpoints/pusht/joint7_fp16.pt."""
from pathlib import Path

ARROW = ('<defs><marker id="{0}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
         '<path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>')


def text(x, y, s, cls="", a="middle"):
    return f'<text x="{x}" y="{y}" text-anchor="{a}" class="{cls}">{s}</text>'


def box(x, y, w, h, title, lines=(), cls="n"):
    n = len(lines)
    y0 = y + h / 2 - n * 9 + 5
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" class="{cls}"/>' + text(x + w / 2, y0, title, "t " + cls + "t")
    return s + "".join(text(x + w / 2, y0 + 19 * (i + 1), q, "s " + cls + "t") for i, q in enumerate(lines))


def line(pts, m="a1", cls="l", head=True):
    p = " ".join(f"{x},{y}" for x, y in pts)
    return f'<polyline points="{p}" class="{cls}"' + (f' marker-end="url(#{m})"' if head else "") + "/>"


def plus(x, y):
    return (f'<circle cx="{x}" cy="{y}" r="15" class="n"/><path d="M{x - 7} {y}H{x + 7}M{x} {y - 7}V{y + 7}" class="l"/>')


def svg(w, h, body, label, m):
    return f'<div class="scroll"><svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}">{ARROW.format(m)}{"".join(body)}</svg></div>'


def whole():
    L, M, R = 220, 560, 900                                    # centres: content, action, geometry
    b = [box(60, 10, 320, 52, "Image now", ["224 × 224 × 3"]), box(740, 10, 320, 52, "The same image", ["224 × 224 × 3"]),
         box(430, 10, 260, 52, "Action", ["5 moves × (x, y) = 10 numbers"])]
    b += [line([(L, 62), (L, 88)]), line([(R, 62), (R, 88)]), line([(M, 62), (M, 244)])]
    b += [box(60, 90, 320, 124, "DINOv2 ViT-S/14, frozen", ["resize to 196 × 196", "cut into 14 × 14 patches", "196 tokens × 384"], "c"),
          box(740, 90, 320, 124, "ResNet head, frozen", ["5 residual blocks, each halves the image", "channels 32, 64, 128, 256, 512", "output 512 × 7 × 7"], "g")]
    b += [line([(L, 214), (L, 244)]), line([(R, 214), (R, 244)])]
    b += [box(60, 246, 320, 76, "Average 2 × 2 patches", ["7 × 7 = 49 tokens × 384"], "c"),
          box(740, 246, 320, 76, "Pool, then Linear, GELU, Linear", ["LayerNorm: 1 token × 128"], "g"),
          box(430, 246, 260, 76, "Small MLP", ["10 → 64, SiLU, 64 → 64"])]
    b += [line([(L, 322), (L, 350)]), line([(R, 322), (R, 350)])]
    b += [box(60, 352, 320, 56, "Normalise", ["mean 0, one common scale"], "c"), box(740, 352, 320, 56, "Normalise", ["mean 0, one common scale"], "g")]
    b += [line([(L, 408), (L, 446)]), line([(R, 408), (R, 446)])]
    b += [line([(M, 322), (M, 486), (382, 486)]), line([(M, 486), (738, 486)]), text(M, 506, "same 64 numbers", "s"), text(M, 523, "joined to every token", "s")]
    b += [box(60, 448, 320, 76, "Join action, then Linear", ["384 + 64 = 448 → 512", "same layer for all 49 tokens"], "n"),
          box(740, 448, 320, 76, "Join action, then Linear", ["128 + 64 = 192 → 512", "its own layer"], "n")]
    b += [line([(L, 524), (L, 566)]), line([(R, 524), (R, 566)])]
    # the token strip of one state
    b += ['<rect x="60" y="568" width="1000" height="86" rx="8" class="n"/>']
    b += [f'<rect x="{80 + i * 18.2:.1f}" y="584" width="14" height="26" rx="2" class="cf"/>' for i in range(49)]
    b += ['<rect x="992" y="584" width="48" height="26" rx="2" class="gf"/>']
    b += [text(518, 638, "one state = 49 content tokens + 1 geometry token = 50 tokens × 512", "s")]
    b += [line([(M, 654), (M, 682)])]
    b += [box(60, 684, 1000, 58, "Add two learned position codes", ["which state (1 of 5)  +  which token inside the state (1 of 50)"])]
    b += [line([(M, 742), (M, 770)])]
    b += [f'<rect x="{76 - 8 * i}" y="{788 - 8 * i}" width="1000" height="84" rx="8" class="tf"/>' for i in range(3)]
    b += [text(M, 806, "12 transformer blocks", "t w big"), text(M, 830, "up to 5 states = 250 tokens × 512, all tokens processed together", "s w")]
    b += [line([(M, 872), (M, 900)]), box(60, 902, 1000, 44, "RMSNorm")]
    b += [line([(L, 946), (L, 974)]), line([(R, 946), (R, 974)])]
    b += [box(60, 976, 320, 58, "Linear 512 → 384", ["from each of the 49 content tokens"], "n"), box(740, 976, 320, 58, "Linear 512 → 128", ["from the geometry token"], "n")]
    b += [line([(L, 1034), (L, 1060)]), line([(R, 1034), (R, 1060)]), plus(L, 1077), plus(R, 1077)]
    b += [line([(60, 380), (22, 380), (22, 1077), (203, 1077)], cls="l k"), line([(1060, 380), (1098, 380), (1098, 1077), (917, 1077)], cls="l k")]
    b += [text(560, 1072, "dashed: the current state is added back,", "s"), text(560, 1090, "so the model only learns the change", "s")]
    b += [line([(L, 1092), (L, 1118)]), line([(R, 1092), (R, 1118)])]
    b += [box(60, 1120, 320, 58, "Next content", ["49 × 384"], "c"), box(740, 1120, 320, 58, "Next geometry", ["1 × 128"], "g")]
    b += [line([(380, 1149), (428, 1149)]), line([(740, 1149), (692, 1149)])]
    b += [box(430, 1110, 260, 78, "Training loss", ["squared error to the real next state", "content + geometry, equal weight"])]
    return svg(1120, 1200, b, "Full model: image through DINOv2 and the ResNet head, joined with the action, 12 transformer blocks, two outputs", "a1")


def block():
    b = []
    B = lambda x, y, w, h, *q: box(x, y, w, h, *q)
    A = lambda *p: line(p, "a2")
    b += [text(20, 24, "Half 1: attention, where tokens exchange information", "t", "start")]
    b += [B(20, 92, 110, 60, "Tokens", ["250 × 512"]), A((130, 122), (168, 122)), B(170, 92, 100, 60, "RMSNorm"), A((270, 122), (308, 122))]
    b += [B(310, 72, 150, 100, "Linear", ["512 → 3 × 512", "8 heads of 64"])]
    b += [A((460, 92), (518, 92)), A((460, 152), (706, 152)), B(520, 62, 150, 60, "RMSNorm", ["on Q and K only"]), A((670, 92), (706, 92))]
    b += [text(489, 84, "Q, K", "s"), text(580, 145, "V", "s")]
    b += [B(708, 62, 172, 120, "Attention", ["compare Q with K,", "collect V;", "future states hidden"], "tf"), A((880, 122), (908, 122))]
    b += [B(910, 92, 100, 60, "Linear", ["512 → 512"]), A((1010, 122), (1043, 122)), plus(1060, 122)]
    b += [line([(150, 122), (150, 206), (1060, 206), (1060, 139)], "a2", "l k"), text(600, 224, "skip: the input is added back", "s")]
    b += [line([(1075, 122), (1102, 122), (1102, 250), (75, 250), (75, 328)], "a2")]
    b += [text(120, 284, "Half 2: SwiGLU, where each token is processed alone", "t", "start")]
    b += [B(20, 330, 110, 60, "Tokens", ["250 × 512"]), A((130, 360), (168, 360)), B(170, 330, 100, 60, "RMSNorm"), A((270, 360), (308, 360))]
    b += [B(310, 310, 150, 100, "Linear", ["512 → 2 × 1344", "split into a and b"])]
    b += [A((460, 334), (518, 334)), B(520, 310, 150, 48, "SiLU(a)"), A((670, 334), (706, 334)), A((460, 392), (706, 392)), text(580, 385, "b, the values", "s")]
    b += [B(708, 310, 172, 100, "Multiply", ["SiLU(a) × b:", "a decides what passes"], "tf"), A((880, 360), (908, 360))]
    b += [B(910, 330, 100, 60, "Linear", ["1344 → 512"]), A((1010, 360), (1043, 360)), plus(1060, 360)]
    b += [line([(150, 360), (150, 440), (1060, 440), (1060, 377)], "a2", "l k"), text(600, 458, "skip: the input is added back", "s")]
    b += [line([(1075, 360), (1110, 360)], "a2"), text(1112, 396, "to next", "s", "end"), text(1112, 413, "block", "s", "end")]
    return svg(1120, 470, b, "One transformer block: attention half with a skip connection, then SwiGLU half with a skip connection", "a2")


def mask():
    b, x0, y0, c = [], 150, 70, 62
    b += [text(x0 + 2.5 * c, 22, "may look at state", "t")]
    for i in range(5):
        b += [text(x0 + (i + .5) * c, 56, i + 1, "t"), text(x0 - 14, y0 + (i + .5) * c + 5, f"state {i + 1}", "t", "end")]
        b += [f'<rect x="{x0 + j * c + 2}" y="{y0 + i * c + 2}" width="{c - 4}" height="{c - 4}" rx="5" class="{"tf" if j <= i else "no"}"/>' for j in range(5)]
    b += [text(x0 + 2.5 * c, y0 + 5 * c + 28, "Each square is 50 × 50 tokens. Blue: allowed. Empty: hidden.", "s")]
    return svg(520, 420, b, "Attention mask: each state may look at itself and earlier states only", "a3")


def rollout():
    b, w, g = [], 138, 58
    for k in range(6):
        x = 12 + k * (w + g)
        if k == 0:
            b += [box(x, 60, w, 92, "Now", ["from the camera", "content + geometry"])]
        else:
            b += [f'<rect x="{x}" y="60" width="{w}" height="92" rx="8" class="n k"/>', text(x + w / 2, 92, f"State {k}", "t"),
                  text(x + w / 2, 112, "predicted", "s"), text(x + w / 2, 130, "content + geometry", "s")]
        if k < 5:
            m = x + w + g / 2
            b += [line([(x + w, 106), (x + w + g - 2, 106)], "a4"), line([(m, 40), (m, 98)], "a4"), text(m, 28, f"action {k + 1}", "s")]
    x = 12 + 5 * (w + g) + w / 2
    b += [line([(x, 152), (x, 196)], "a4"), box(x - 330, 198, 400, 76, "Score: distance to the goal image's state", ["geometry only, content only, or both", "(each divided by its typical distance)"], "tf")]
    b += [text(12, 222, "Each arrow is one pass through the 12 blocks.", "s", "start"), text(12, 242, "Earlier keys and values are kept, so the past is computed once.", "s", "start"),
          text(12, 262, "200 action plans per round, 30 rounds, then the first action is done for real.", "s", "start")]
    return svg(1144, 290, b, "Planning rollout: five predicted states, each from the previous prediction and the next action", "a4")


CSS = """
:root{color-scheme:light dark;--bg:light-dark(#fff,#0d1226);--ink:light-dark(#141a33,#eef1ff);--soft:light-dark(#4a5273,#b3bce0);--line:light-dark(#8f98b8,#5b679c);--con:light-dark(#b84a00,#ff9c57);--conb:light-dark(#fff1e6,#3a2012);--geo:light-dark(#2b50cf,#8ca6ff);--geob:light-dark(#e9eeff,#18244f);--tf:#3558d6}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:40px max(16px,2vw) 64px}
h1,h2{font-family:Outfit,system-ui,sans-serif;font-weight:600;line-height:1.1;margin:0;text-wrap:balance}h1{font-size:clamp(32px,5vw,48px)}h2{font-size:clamp(24px,3vw,32px)}
section{margin-top:64px}p{max-width:68ch;margin:12px 0 0}figure{margin:24px 0 0}figcaption{margin-top:12px;color:var(--soft);font-size:15px;max-width:72ch}
.scroll{overflow-x:auto}svg{display:block;width:100%;min-width:940px;height:auto;color:var(--ink)}.small svg{min-width:0;max-width:520px}
.two{display:grid;grid-template-columns:minmax(0,520px) minmax(0,1fr);gap:40px;align-items:center}@media(max-width:800px){.two{grid-template-columns:minmax(0,1fr)}}
text{fill:var(--ink);font-family:Inter,system-ui,sans-serif}.t{font-size:15px;font-weight:600}.s{font-size:13px}.big{font-size:20px}.w,.tft{fill:#fff}
.n{fill:var(--bg);stroke:var(--line);stroke-width:1.5}.c{fill:var(--conb);stroke:var(--con);stroke-width:2}.g{fill:var(--geob);stroke:var(--geo);stroke-width:2}
.tf{fill:var(--tf);stroke:var(--bg);stroke-width:1.5}.no{fill:none;stroke:var(--line)}.cf{fill:#ff8a3d}.gf{fill:#4169e1}
.l{fill:none;stroke:currentColor;stroke-width:1.5}.k{stroke-dasharray:6 5}
"""

HTML = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Push-T model in detail</title>
<meta name="claude:search" content="Detailed architecture diagram of the Push-T joint world model: DINOv2 content tokens, ResNet geometry token, action embedding, 12 causal transformer blocks, two output heads, the inside of one block, the attention mask and the planning rollout, with every tensor size.">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Outfit:wght@600&family=Inter:wght@400;600&display=swap">
<style>{CSS}</style></head><body><main>
<h1>The Push-T model, layer by layer</h1>
<p>This is the 7×7 version, with the sizes it was trained with. Orange is content (what), blue is geometry (where). The joint model has 38 million trained numbers; both encoders stay frozen.</p>
<section><h2>From image and action to the next state</h2>
<figure>{whole()}<figcaption>The state and the action taken in it go in at the top; the next content and geometry come out at the bottom. The real next state is used only in the loss, never as an input.</figcaption></figure></section>
<section><h2>Inside one of the 12 blocks</h2>
<figure>{block()}<figcaption>The same parts as in recent LLMs: normalise first, attention, then a gated feed-forward layer, each with a skip connection. Each block has its own weights.</figcaption></figure></section>
<section class="two"><div><h2>What each state may look at</h2><p>All 50 tokens of a state see each other, so content and geometry inform each other at every block. They also see every earlier state, and never a later one.</p>
<p>An LLM does this word by word. Here it is state by state.</p></div><figure class="small">{mask()}</figure></section>
<section><h2>How it imagines the future when planning</h2>
<figure>{rollout()}<figcaption>Planning starts from one camera image. From then on the model feeds on its own predictions, five steps ahead. One step is five small moves of the agent. The first four plans score only state 5, as drawn; later plans score all five states, the later ones counting more.</figcaption></figure></section>
</main></body></html>
"""
Path(__file__).with_name("model_detail.html").write_text(HTML, encoding="utf-8")
