
Avr plant
 · PY
"""
AVR (Automatic Voltage Regulator) plant model.
 
Four first-order blocks, each K / (1 + tau*s):
  Amplifier -> Exciter -> Generator  (forward path)
  Sensor                             (feedback path)
 
Closed loop:  Vt/Vref = G(s) / (1 + G(s)H(s))
  G(s) = amplifier * exciter * generator
  H(s) = sensor
"""
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
 
# ---- Block parameters (gain K, time constant tau in seconds) ----
KA, TA = 10.0, 0.1    # amplifier
KE, TE = 1.0, 0.4     # exciter
KG, TG = 1.0, 1.0     # generator
KR, TR = 1.0, 0.05    # sensor
 
 
def first_order(K, tau):
    """Return (num, den) for K / (1 + tau*s)."""
    return np.array([K]), np.array([tau, 1.0])
 
 
def series(*blocks):
    """Multiply transfer functions together."""
    num, den = np.array([1.0]), np.array([1.0])
    for n, d in blocks:
        num = np.polymul(num, n)
        den = np.polymul(den, d)
    return num, den
 
 
# Build the blocks
amp = first_order(KA, TA)
exc = first_order(KE, TE)
gen = first_order(KG, TG)
sen = first_order(KR, TR)
 
# Forward path G(s) and feedback H(s)
G_num, G_den = series(amp, exc, gen)
H_num, H_den = sen
 
# Open loop G(s)H(s)
OL_num, OL_den = series((G_num, G_den), (H_num, H_den))
 
# Closed loop: G / (1 + GH)  ->  (Gn*Hd) / (Gd*Hd + Gn*Hn)
CL_num = np.polymul(G_num, H_den)
CL_den = np.polyadd(np.polymul(G_den, H_den), np.polymul(G_num, H_num))
 
closed_loop = signal.TransferFunction(CL_num, CL_den)
 
# ---- Results ----
print("Open-loop  num:", OL_num)
print("Open-loop  den:", OL_den)
print("Closed-loop num:", CL_num)
print("Closed-loop den:", CL_den)
print("Closed-loop poles:", np.round(np.roots(CL_den), 4))
 
dc_gain = CL_num[-1] / CL_den[-1]
print(f"Steady-state output for 1 pu step: {dc_gain:.4f} pu")
print(f"Steady-state error: {1 - dc_gain:.4f} pu")
 
# Step response
t = np.linspace(0, 10, 2000)
t, y = signal.step(closed_loop, T=t)
 
plt.plot(t, y)
plt.axhline(dc_gain, linestyle="--", linewidth=0.8)
plt.title("AVR terminal voltage - step response")
plt.xlabel("Time (s)")
plt.ylabel("Vt (pu)")
plt.grid(True)
plt.show()
