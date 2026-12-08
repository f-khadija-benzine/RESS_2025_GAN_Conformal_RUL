"""Lucid Standard Import specs for the paper figures (one colour per step).

Step 1 data preparation and staging   blue
Step 2 generative augmentation         green
Step 3 multi-task network              orange
Step 4 cross-conformal calibration     purple
Output                                 yellow
"""
import json, os
FONT = os.environ.get("FIGFONT", "Liberation Serif")

COL = {1: ("#DCE9F7", "#5B8DC9"), 2: ("#DDEFD9", "#6AA84F"), 3: ("#FDE7D2", "#E69138"),
       4: ("#E6E0F3", "#8E7CC3"), 0: ("#FFF2CC", "#D6B656"), 9: ("#EEF0F3", "#7F8893")}
INK = "#1F2328"


def P(text, size=10, bold=False, align="center"):
    t = f"<b>{text}</b>" if bold else text
    return f'<p style="font-size:{size}pt;text-align:{align};font-family:{FONT}">{t}</p>'


def box(i, x, y, w, h, html, step):
    fill, stroke = COL[step]
    return {"id": i, "type": "rectangle", "boundingBox": {"x": x, "y": y, "w": w, "h": h}, "text": html,
            "style": {"fill": {"type": "color", "color": fill}, "stroke": {"color": stroke, "width": 2, "style": "solid"},
                      "textColor": INK}}


def num(i, x, y, n, step):
    _, stroke = COL[step]
    return {"id": i, "type": "circle", "boundingBox": {"x": x, "y": y, "w": 46, "h": 46},
            "text": P(str(n), 11, True),
            "style": {"fill": {"type": "color", "color": "#FFFFFF"}, "stroke": {"color": stroke, "width": 2, "style": "solid"},
                      "textColor": INK}}


def note(i, x, y, w, h, text):
    return {"id": i, "type": "text", "boundingBox": {"x": x, "y": y, "w": w, "h": h},
            "text": f'<p style="font-size:8pt;text-align:center;color:#4A4F57">{text}</p>'}


def ln(i, a, pa, b, pb, kind="straight", dash=False, label=None, pos=0.5, side="top", color="#3D4450"):
    L = {"id": i, "lineType": kind,
         "endpoint1": {"type": "shapeEndpoint", "style": "none", "shapeId": a, "position": {"x": pa[0], "y": pa[1]}},
         "endpoint2": {"type": "shapeEndpoint", "style": "arrow", "shapeId": b, "position": {"x": pb[0], "y": pb[1]}},
         "stroke": {"color": color, "width": 2, "style": "dashed" if dash else "solid"}}
    if label:
        L["text"] = [{"text": label if label.startswith("<") else f'<span style="font-size:13pt;font-family:{FONT}">{label}</span>', "position": pos, "side": side}]
    return L


def doc(title, shapes, lines):
    return {"version": 1, "pages": [{"id": "p1", "title": title, "shapes": shapes, "lines": lines}]}


def grey(t):
    return f'<p style="font-size:8pt;text-align:center;color:#4A4F57">{t}</p>'


# ---------------- global pipeline ----------------
# printed at 7.2 in: 13pt Lucid text renders at about 7.3 pt, 15pt titles at 8.5 pt
W, H, Y, G = 320, 200, 110, 90
xs = [40 + k * (W + G) for k in range(5)]
T, B = 15, 13
def gg(t):
    return f'<p style="font-size:{B}pt;text-align:center;color:#4A4F57;font-family:{FONT}">{t}</p>'
S = [
    box("s1", xs[0], Y, W, H, P("Data preparation", T, True) + P("a&nbsp; Features<br>b&nbsp; Health indicator<br>c&nbsp; Stages, RUL", B), 1),
    box("s2", xs[1], Y, W, H, P("Augmentation", T, True) + P("Stage-conditioned<br>WGAN-GP", B) + gg("training only"), 2),
    box("s3", xs[2], Y, W, H, P("Multi-task network", T, True) + P("RUL + stage heads", B) + gg("BiLSTM, attention"), 3),
    box("s4", xs[3], Y, W, H, P("Conformal calibration", T, True) + P("CV+ per<br>predicted stage", B), 4),
    box("s5", xs[4], Y, W, H, P("Output", T, True) + P("RUL, stage,<br>interval", B), 0),
]
for k in range(4):
    c = {"id": f"n{k+1}", "type": "circle", "boundingBox": {"x": xs[k], "y": Y - 78, "w": 58, "h": 58},
         "text": P(str(k + 1), 16, True),
         "style": {"fill": {"type": "color", "color": "#FFFFFF"}, "stroke": {"color": COL[k + 1][1], "width": 3, "style": "solid"}, "textColor": INK}}
    S.append(c)
L = [ln("g12", "s1", (1, .5), "s2", (0, .5)),
     ln("g23", "s2", (1, .5), "s3", (0, .5)),
     ln("g34", "s3", (1, .5), "s4", (0, .5)),
     ln("g45", "s4", (1, .5), "s5", (0, .5)),
     ln("g14", "s1", (.5, 1), "s4", (.5, 1), kind="elbow", dash=True)]
S.append({"id": "lab", "type": "text", "boundingBox": {"x": 615, "y": 356, "w": 400, "h": 44},
          "text": f'<p style="font-size:{B}pt;text-align:center;font-family:{FONT}">real bearings only</p>'})
GLOBAL = doc("Framework pipeline", S, L)

def badge(i, x, y, n):
    return {"id": i, "type": "circle", "boundingBox": {"x": x, "y": y, "w": 58, "h": 58}, "text": P(str(n), 16, True),
            "style": {"fill": {"type": "color", "color": "#FFFFFF"}, "stroke": {"color": COL[n][1], "width": 3, "style": "solid"}, "textColor": INK}}


def bx(i, x, y, w, h, title, sub, step):
    return box(i, x, y, w, h, P(title, T, True) + (P(sub, B) if sub else ""), step)


# ---------------- Step 2: conditional WGAN-GP ----------------
def head(i, x, y, w, t):
    return {"id": i, "type": "text", "boundingBox": {"x": x, "y": y, "w": w, "h": 50},
            "text": f'<p style="font-size:{T}pt;text-align:left;font-family:{FONT}"><b>{t}</b></p>'}
BH = 110
S2 = [
    badge("n2", 40, 20, 2),
    head("ta", 120, 24, 900, "(a) Training, on windows of all three stages"),
    bx("z", 40, 120, 220, BH, "Noise z", "", 9),
    bx("c", 40, 290, 220, BH, "Stage c", "", 9),
    bx("G", 340, 195, 260, 120, "Generator", "Conv + BiLSTM", 2),
    bx("xs", 680, 115, 300, 120, "Synthetic window", "stage c", 2),
    bx("xr", 680, 290, 300, 120, "Real window", "stage c", 9),
    bx("D", 1060, 195, 260, 120, "Critic", "Conv + BiLSTM", 2),
    bx("L", 1060, 450, 260, 120, "Wasserstein loss", "+ gradient penalty", 2),
    head("tb", 40, 640, 900, "(b) Augmentation, after training"),
    bx("in2", 40, 740, 260, 120, "Noise z", "c = near-failure", 9),
    bx("G2", 380, 740, 300, 120, "Trained generator", "", 2),
    bx("syn", 760, 740, 300, 120, "Synthetic windows", "near-failure", 2),
    bx("tr", 1140, 740, 300, 120, "Training set", "of Step 3 only", 3),
]
L2 = [ln("l1", "z", (1, .5), "G", (0, .3)), ln("l2", "c", (1, .5), "G", (0, .7)),
      ln("l3", "G", (1, .3), "xs", (0, .5)), ln("l4", "xs", (1, .5), "D", (0, .3)),
      ln("l5", "xr", (1, .5), "D", (0, .7)),
      ln("l6", "D", (.5, 1), "L", (.5, 0)),
      ln("u1", "L", (0, .5), "G", (.5, 1), kind="elbow", dash=True, label="update generator", pos=0.35, side="top"),
      ln("u2", "L", (1, .5), "D", (1, .5), kind="elbow", dash=True, label="update critic", pos=0.5, side="top"),
      ln("b1", "in2", (1, .5), "G2", (0, .5)), ln("b2", "G2", (1, .5), "syn", (0, .5)),
      ln("b3", "syn", (1, .5), "tr", (0, .5))]
GAN = doc("Step 2 generative augmentation", S2, L2)

# ---------------- Step 3: multi-task network ----------------
S3 = [
    badge("n3", 40, 20, 3),
    bx("in", 40, 190, 230, BH, "Window", "32 &times; 20", 9),
    bx("enc", 340, 190, 250, BH, "BiLSTM", "2 layers", 3),
    bx("att", 660, 190, 250, BH, "Attention", "context vector", 3),
    bx("rh", 990, 90, 250, BH, "RUL head", "&ycirc; in [0, 1]", 3),
    bx("sh", 990, 290, 250, BH, "Stage head", "3 stages", 3),
    bx("loss", 1320, 190, 250, BH, "Joint loss", "MSE + &lambda; CE", 3),
]
L3 = [ln("m1", "in", (1, .5), "enc", (0, .5)), ln("m2", "enc", (1, .5), "att", (0, .5)),
      ln("m3", "att", (1, .3), "rh", (0, .5)), ln("m4", "att", (1, .7), "sh", (0, .5)),
      ln("m5", "rh", (1, .5), "loss", (0, .3)), ln("m6", "sh", (1, .5), "loss", (0, .7))]
MT = doc("Step 3 multi-task network", S3, L3)

# ---------------- Step 4: cross-conformal scheme ----------------
fill4, stroke4 = COL[4]
HEAD, TR, HO, TE = "#EEF0F3", "#FDE7D2", fill4, "#FFF2CC"
CW, CH, GX, GY = 200, 72, 40, 100
S4 = [badge("n4", 40, 20, 4)]
def cell(i, col, row, text, fill, bold=False):
    return {"id": i, "type": "rectangle", "boundingBox": {"x": GX + col * CW, "y": GY + row * CH, "w": CW, "h": CH},
            "text": P(text, B, bold), "style": {"fill": {"type": "color", "color": fill},
            "stroke": {"color": "#FFFFFF", "width": 3, "style": "solid"}, "textColor": INK}}
for x, t in enumerate(["Group 1", "Group 2", "Group 3", "Group 4", "Test"]):
    S4.append(cell(f"h{x}", x + 1, 0, t, HEAD, True))
for j in range(1, 5):
    S4.append(cell(f"r{j}", 0, j, f"Model {j}", HEAD, True))
    for g in range(1, 5):
        S4.append(cell(f"c{j}{g}", g, j, "Residuals" if g == j else "Train", HO if g == j else TR))
    S4.append(cell(f"p{j}", 5, j, "Predict", TE))
gb = GY + 5 * CH  # 460
S4 += [bx("R", 240, gb + 90, 560, 120, "Residuals R = |y &minus; &ycirc;|", "grouped by predicted stage", 4),
       bx("A", 840, gb + 90, 400, 120, "Test predictions", "mean of four models", 0),
       bx("O", 360, gb + 280, 560, 110, "CV+ interval", "per predicted stage", 4)]
L4 = [ln("k1", "c42", (.5, 1), "R", ((GX + 2.5 * CW - 240) / 560, 0)),
      ln("k2", "p4", (.5, 1), "A", ((GX + 5.5 * CW - 840) / 400, 0)),
      ln("k3", "R", (.5, 1), "O", ((520 - 360) / 560, 0)),
      ln("k4", "A", (.5, 1), "O", (1, .5), kind="elbow")]
CV = doc("Step 4 cross-conformal calibration", S4, L4)

for name, d in (("fig_global", GLOBAL), ("fig_step2_gan", GAN), ("fig_step3_multitask", MT), ("fig_step4_cvplus", CV)):
    open(f"{name}.json", "w").write(json.dumps(d))
    print(name, len(json.dumps(d)))
