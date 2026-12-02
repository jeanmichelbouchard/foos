"""Draws the goal detector circuit for a Raspberry Pi alone, wired through one 8-wire network cable (RJ45 plug + jack)
between a board next to the Pi and a jack on the table, with one range trimmer per goal and the indicator leds next to
the trimmers. Each led has its own twisted pair; both receivers share one 3.3 V / GND pair, split in the jack.

    python draw_circuit_rj45.py     writes doc/goal_detector_circuit_rj45.png and .pdf

Needs matplotlib.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle

RED, BLUE, BLACK, GREY, ORANGE, PURPLE = "#c62828", "#1565c0", "#111111", "#666666", "#e65100", "#6a1b9a"
fig, ax = plt.subplots(figsize=(8.5, 11))
ax.set_xlim(0, 200); ax.set_ylim(-112, 147); ax.set_aspect("equal"); ax.axis("off")


def wire(pts, color=BLACK):
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=1.3, solid_capstyle="round", solid_joinstyle="round")


def dot(x, y, color=BLACK):
    ax.add_patch(Circle((x, y), 0.8, color=color, zorder=5))


def zigzag(x0, x1, y):
    n, a = 6, 1.2
    xs = [x0, x0 + 1] + [x0 + 1 + (x1 - x0 - 2) * (k + 0.5) / n for k in range(n)] + [x1 - 1, x1]
    ys = [y, y] + [y + a * (1 if k % 2 == 0 else -1) for k in range(n)] + [y, y]
    ax.plot(xs, ys, color=BLACK, lw=1.3)


def resistor_h(x0, x1, y, label, value, pot=False):
    zigzag(x0, x1, y)
    if pot:
        m = (x0 + x1) / 2
        ax.annotate("", (m + 3.4, y + 3.4), (m - 3.4, y - 3.4), arrowprops={"arrowstyle": "-|>", "color": BLACK, "lw": 1.1})
    ax.text((x0 + x1) / 2, y + 3.0, label, fontsize=7.5, weight="bold", ha="center")
    ax.text((x0 + x1) / 2, y - 4.6, value, fontsize=6.5, ha="center")


def led_triangle(x, y_anode, y_cathode, fill, label, where, side=1):
    """Vertical led between y_anode and y_cathode (either order), light arrows to the right."""
    s = 1 if y_anode > y_cathode else -1           # +1: current flows downwards
    m = (y_anode + y_cathode) / 2
    wire([(x, y_anode), (x, m + 1.8 * s)]); wire([(x, m - 1.8 * s), (x, y_cathode)])
    ax.add_patch(Polygon([(x - 2.1, m + 1.8 * s), (x + 2.1, m + 1.8 * s), (x, m - 1.8 * s)], closed=True, fc=fill, ec=BLACK, lw=1.3))
    ax.plot([x - 2.1, x + 2.1], [m - 1.8 * s, m - 1.8 * s], color=BLACK, lw=1.5)
    for d in (0, 1.6):
        ax.annotate("", (x + 4.8, m + 0.8 - d), (x + 2.6, m + 2.0 - d), arrowprops={"arrowstyle": "->", "color": BLACK, "lw": 0.9})
    ax.text(x - 3.0 * side, m + 1.2, label, fontsize=7.5, weight="bold", va="center", ha="right" if side > 0 else "left")
    ax.text(x - 3.0 * side, m - 2.2, where, fontsize=6, va="center", ha="right" if side > 0 else "left")


def led_h(x0, x1, y, label):
    """Horizontal IR led, anode left, cathode right."""
    m = (x0 + x1) / 2
    wire([(x0, y), (m - 1.8, y)]); wire([(m + 1.8, y), (x1, y)])
    ax.add_patch(Polygon([(m - 1.8, y + 2.1), (m - 1.8, y - 2.1), (m + 1.8, y)], closed=True, fc="white", ec=BLACK, lw=1.3))
    ax.plot([m + 1.8, m + 1.8], [y - 2.1, y + 2.1], color=BLACK, lw=1.5)
    for d in (0, 1.6):
        ax.annotate("", (m + 1.6 + d, y + 4.6), (m + 0.4 + d, y + 2.4), arrowprops={"arrowstyle": "->", "color": BLACK, "lw": 0.9})
    ax.text(m, y - 4.2, label, fontsize=7, weight="bold", ha="center", va="center")


def indicator(x, y_supply, y_out, rname, dname, skip=0):
    """3.3 V -> resistor -> indicator led -> receiver output (y_out above or below y_supply); skip: plain wire first."""
    s = 1 if y_out > y_supply else -1
    dot(x, y_supply, RED)
    wire([(x, y_supply), (x, y_supply + skip * s)])
    y_supply += skip * s
    r_end = y_supply + 9 * s
    n, a = 6, 1.2
    ys = [y_supply, y_supply + s] + [y_supply + s + (7 * s) * (k + 0.5) / n for k in range(n)] + [r_end - s, r_end]
    xs = [x, x] + [x + a * (1 if k % 2 == 0 else -1) for k in range(n)] + [x, x]
    ax.plot(xs, ys, color=BLACK, lw=1.3)
    ax.text(x + 2.6, y_supply + 4.5 * s + 1.4, rname, fontsize=7.5, weight="bold", va="center")
    ax.text(x + 2.6, y_supply + 4.5 * s - 1.8, "1 kΩ", fontsize=6.5, va="center")
    led_triangle(x, r_end, y_out, "#ffe082", dname, "indicator", side=1)
    dot(x, y_out, BLUE)


def capacitor(x, y_plus, y_minus, label):
    m = (y_plus + y_minus) / 2
    s = 1 if y_plus > y_minus else -1
    wire([(x, y_plus), (x, m + 0.7 * s)]); wire([(x, m - 0.7 * s), (x, y_minus)])
    ax.plot([x - 2, x + 2], [m + 0.7 * s, m + 0.7 * s], color=BLACK, lw=1.7)
    ax.plot([x - 2, x + 2], [m - 0.7 * s, m - 0.7 * s], color=BLACK, lw=3.0)
    ax.text(x - 2.6, m + 2.2 * s, "+", fontsize=7, ha="center", va="center")
    dot(x, y_plus, RED); dot(x, y_minus)
    ax.text(x + 2.8, m, label, fontsize=6, va="center")


def receiver(x, rows, label):
    """Receiver box; rows = {"OUT": y, "GND": y, "Vs": y}, pins on the left side at x."""
    lo, hi = min(rows.values()) - 4, max(rows.values()) + 4
    ax.add_patch(Rectangle((x, lo), 11, hi - lo, fc="white", ec=BLACK, lw=1.3))
    ax.add_patch(Circle((x + 11, (lo + hi) / 2), 2.2, fc="white", ec=BLACK, lw=1.1, zorder=0))
    for name, y in rows.items():
        ax.text(x + 0.7, y, name, fontsize=6, va="center")
    ax.text(x + 8.6, (lo + hi) / 2, label, fontsize=6, weight="bold", va="center", ha="center", rotation=90)


def flag(x, y, text, color):
    """Net label: this point is connected to the named supply."""
    ax.text(x - 0.8, y, text, fontsize=6.5, color=color, weight="bold", ha="right", va="center")


def zone(x0, y0, x1, y1, title):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=GREY, lw=0.9, ls=(0, (4, 2))))
    ax.text(x0 + 1.2, y1 - 1.0, title, fontsize=6.8, color=GREY, weight="bold", va="top")


# ---- rows (y) ------------------------------------------------------------------------------------------------------------
LED1P, LED1N, OUT1, V33, GND, OUT2, LED2P, LED2N = 122, 116, 96, 70, 64, 38, 22, 16
VS1, GND1, VS2, GND2 = 80, 88, 54, 46            # receiver supplies after the split in the jack
PWM, GNDQ = 0, -10

# ---- zones ---------------------------------------------------------------------------------------------------------------
zone(29, -16, 93, 136, "BOARD next to the Pi")
zone(109, 6, 141, 136, "JACK on the table")
zone(143, 72, 199, 136, "GOAL 1 mount (team black)")
zone(143, 6, 199, 66, "GOAL 2 mount (team yellow)")

# ---- Raspberry Pi header -------------------------------------------------------------------------------------------------
ax.add_patch(Rectangle((3, -16), 23, 152, fc="#f3f6f1", ec=BLACK, lw=1.5))
ax.text(14.5, 138.5, "Raspberry Pi", fontsize=9, weight="bold", ha="center")
ax.text(14.5, -18, "40-pin header\n(physical pin\nnumbers)", fontsize=6.5, ha="center", va="top", color=GREY)
for y, pin, name in ((LED1P, "pin 2", "5 V"), (OUT1, "pin 8", "GPIO14"), (V33, "pin 17", "3V3"), (GND, "pin 20", "GND"),
                     (OUT2, "pin 26", "GPIO7"), (PWM, "pin 12", "GPIO18 (PWM)"), (GNDQ, "pin 6", "GND")):
    ax.text(25, y + 1.3, pin, fontsize=7, weight="bold", ha="right", va="center")
    ax.text(25, y - 1.6, name, fontsize=5.8, ha="right", va="center", color=GREY)

# ---- RJ45 ----------------------------------------------------------------------------------------------------------------
RJ = {LED1P: "1 w-or", LED1N: "2 or", OUT1: "4 bl", V33: "3 w-gn", GND: "6 gn", OUT2: "5 w-bl", LED2P: "7 w-br", LED2N: "8 br"}
ax.add_patch(Rectangle((95, 10), 12, 120, fc="#eeeeee", ec=BLACK, lw=1.3))
ax.text(101, 132, "RJ45", fontsize=8.5, weight="bold", ha="center")
ax.text(101, 8.5, "cable,\nT568B", fontsize=6, ha="center", va="top", color=GREY)
for y, t in RJ.items():
    ax.text(101, y + 1.6, t, fontsize=5.8, ha="center", va="center")

# ---- board: led drive, one resistor + one trimmer per goal, Q1 switches both returns at 38 kHz ---------------------------
wire([(26, LED1P), (48, LED1P)], PURPLE)
resistor_h(48, 58, LED1P, "R1", "100 Ω"); wire([(58, LED1P), (63, LED1P)])
resistor_h(63, 78, LED1P, "RV1", "10 kΩ trimmer", pot=True); wire([(78, LED1P), (95, LED1P)], ORANGE)
flag(48, LED2P, "5 V", PURPLE)
resistor_h(48, 58, LED2P, "R2", "100 Ω"); wire([(58, LED2P), (63, LED2P)])
resistor_h(63, 78, LED2P, "RV2", "10 kΩ trimmer", pot=True); wire([(78, LED2P), (95, LED2P)], ORANGE)
X = 88
wire([(95, LED1N), (X, LED1N), (X, LED2N)], ORANGE); wire([(95, LED2N), (X, LED2N)], ORANGE); dot(X, LED2N, ORANGE)
QY = PWM
wire([(X, LED2N), (X, QY + 5.5)], ORANGE)
ax.add_patch(Circle((X - 2, QY), 6.0, fc="white", ec=BLACK, lw=1.1))
ax.plot([X - 4.5, X - 4.5], [QY - 4, QY + 4], color=BLACK, lw=2.2)
wire([(X, QY + 5.5), (X - 4.5, QY + 1.8)]); wire([(X - 4.5, QY - 1.8), (X, QY - 5.5), (X, GNDQ)])
ax.annotate("", (X - 3.9, QY + 2.3), (X - 0.9, QY + 4.75), arrowprops={"arrowstyle": "-|>", "color": BLACK, "lw": 1.1})
ax.text(X - 13, QY + 7.6, "Q1 2N3906", fontsize=7, weight="bold", ha="center")
ax.text(X + 0.9, QY + 6.4, "E", fontsize=6); ax.text(X + 0.9, QY - 7.8, "C", fontsize=6); ax.text(X - 9.0, QY + 1.0, "B", fontsize=6)
resistor_h(62, 74, QY, "R3", "1 kΩ"); wire([(74, QY), (X - 4.5, QY)])
wire([(26, QY), (62, QY)], BLUE); ax.text(44, QY + 1.4, "38 kHz", fontsize=6.5, color=BLUE, ha="center")
wire([(26, GNDQ), (X, GNDQ)]); dot(X, GNDQ)
ax.text(60, GNDQ - 3.4, "led return: GND pin 6 (optional earth wire: pin 39)", fontsize=5.8, ha="center", color=GREY)

# ---- board: receiver supply, outputs and indicator leds (next to the trimmers) --------------------------------------------
wire([(26, V33), (95, V33)], RED); wire([(26, GND), (95, GND)])
wire([(26, OUT1), (95, OUT1)], BLUE); wire([(26, OUT2), (95, OUT2)], BLUE)
indicator(40, V33, OUT1, "R4", "D1")
indicator(70, V33, OUT2, "R5", "D2", skip=10)
ax.text(60, V33 + 1.3, "3.3 V", fontsize=6.5, color=RED, ha="center")
ax.text(60, GND - 3.4, "GND (receivers)", fontsize=6.2, ha="center")

# ---- jack: split the receiver supply, one filter per goal -----------------------------------------------------------------
for y in (LED1P, LED1N, LED2P, LED2N):
    wire([(107, y), (143, y)], ORANGE)
wire([(107, OUT1), (143, OUT1)], BLUE); wire([(107, OUT2), (143, OUT2)], BLUE)
XG, XV = 111, 114
wire([(107, GND), (XG, GND)]); wire([(XG, GND2), (XG, GND1)]); dot(XG, GND)
wire([(XG, GND1), (143, GND1)]); wire([(XG, GND2), (143, GND2)]); dot(XG, GND1); dot(XG, GND2)
wire([(107, V33), (XV, V33)], RED); wire([(XV, VS2), (XV, VS1)], RED); dot(XV, V33, RED)
for y, r, c in ((VS1, "R6", "C1"), (VS2, "R7", "C2")):
    wire([(XV, y), (117, y)], RED); dot(XV, y, RED)
    resistor_h(117, 127, y, r, "100 Ω"); wire([(127, y), (143, y)], RED)
capacitor(135, VS1, GND1, "C1 100 µF")
capacitor(135, VS2, GND2, "C2 100 µF")

# ---- goals: receiver + IR led --------------------------------------------------------------------------------------------
for vs, gnd, out, lp, ln, n in ((VS1, GND1, OUT1, LED1P, LED1N, 1), (VS2, GND2, OUT2, LED2P, LED2N, 2)):
    wire([(143, vs), (162, vs)], RED); wire([(143, gnd), (162, gnd)]); wire([(143, out), (162, out)], BLUE)
    receiver(162, {"OUT": out, "GND": gnd, "Vs": vs}, "IR%d TSSP58038" % n)
    wire([(143, lp), (165, lp)], ORANGE); led_h(165, 177, lp, "LED%d (IR)" % n)
    wire([(177, lp), (185, lp), (185, ln), (143, ln)], ORANGE)

# ---- title and notes -----------------------------------------------------------------------------------------------------
ax.text(100, 146, "Goal detectors on a Raspberry Pi alone: one network cable (RJ45), one trimmer per goal",
        fontsize=9.5, weight="bold", ha="center", va="top")
notes = [
    "WHERE EACH PART GOES",
    "  Board next to the Pi: R1 + RV1, R2 + RV2, Q1 + R3, and the indicators D1 + R4 next to RV1, D2 + R5 next to RV2 (adjust",
    "      each trimmer while watching its indicator).",
    "  Jack on the table: the split of the receivers' 3.3 V and GND, and one filter per goal (R6 + C1, R7 + C2).",
    "  Goal mounts: only the IR led and the receiver. 5 wires from the jack to each goal: twist the two led wires together and",
    "      keep that pair a few cm away from the 3 receiver wires. If a goal is more than about 50 cm from the jack, solder",
    "      its filter at the receiver instead.",
    "CABLE (T568B colours): each led has its own pair, so its 38 kHz current never shares a pair with a receiver wire.",
    "  orange 1 / 2: LED1 + / LED1 -     brown 7 / 8: LED2 + / LED2 -     green 3 / 6: 3.3 V / GND receivers     blue 4 / 5: OUT1 / OUT2",
    "  Check every pin end to end with an ohmmeter before plugging in: swapping Vs and GND can destroy a receiver.",
    "PARTS",
    "  R1, R2 100 Ω: at most about 30 mA per led with its trimmer at 0 Ω ((5 V - 0.7 V Q1 - 1.35 V led) / 100 Ω). 220 Ω: about 13 mA.",
    "  RV1, RV2 (wiper + one end): reflective mode, raise the trimmer until the opposite wall no longer lights the indicator,",
    "      then check that the ball does. Light barrier: trimmer at 0 Ω.",
    "  Q1 is an emitter follower: both leds on while GPIO18 is low, fully off while it is high (up to 60 mA in total: fine).",
    "  C1, C2: electrolytic, the side marked with a stripe (-) to GND.   R6, R7 100 Ω: with C1/C2, filter the receiver supply.",
    "  D1, D2: indicator leds, red or yellow. Lit while the receiver sees the IR light (reflective: ball in front of it).",
    "  If a TV or a hand still lights an indicator: 10 kΩ between OUT and Vs at the receiver, and/or an earth wire on pin 39.",
    "  Receiver outputs: pin 8 = team black, pin 26 = team yellow (io_raspberry_pins in config.py).",
    "  Pinouts, legs down: 2N3906 flat face towards you: E B C.   TSSP58038 lens towards you: OUT GND Vs.   Led: long leg = +.",
    "  Lines that cross without a dot are not connected. Labels \"5 V\" are connected to pin 2.",
    "Test without foos:  gpio mode 1 pwm && gpio pwm-ms && gpio pwmr 5 && gpio pwmc 101 && gpio pwm 1 2",
]
ax.plot([2, 198], [-27, -27], color=GREY, lw=0.6)
for i, t in enumerate(notes):
    ax.text(2, -29 - 3.75 * i, t, fontsize=6.4, va="top", weight="bold" if t.isupper() else "normal")

out = Path(__file__).resolve().parents[2] / "doc"
fig.subplots_adjust(left=0.02, right=0.98, top=0.99, bottom=0.01)
fig.savefig(str(out / "goal_detector_circuit_rj45.png"), dpi=150)
fig.savefig(str(out / "goal_detector_circuit_rj45.pdf"))
print("written to", out)
