"""Static preregistration before any new simulation; not learned on either held-out bank."""
from itertools import product
from math import sqrt
KP=(64.,81.,100.,144.)
G=(.60,.80,1.00)
ASSUMED=(0,1,2)
GRID={f'fixed-k{int(k):03d}-g{round(g*100):03d}-d{d}':(k,2*sqrt(k),g,d) for k,g,d in product(KP,G,ASSUMED)}
WEAK='fixed-k064-g060-d0'
RESOURCE='fixed-k081-g080-d1'
R81_STRONG='fixed-k144-g080-d0'
SEL={f'ema{h:02d}-m{int(m*100):02d}-hold{d:02d}':(h,m,d) for h,m,d in product((4,10),(.08,.18),(5,10))}
READY=6
PERSIST=2
EXCITE_FRACTION=.0025
SCORE_WIDTH=(.004,.004,.055,.055)  # rad,rad,rad/s,rad/s; same no noise label on every case.
LOSS_CAP=12.
FINISH_FLOOR=.75
OBS_BAND_DEG=.75
EARLY_N=15  # 0.30 seconds
LATE_END=35 # 0.70 seconds
MIN_MEAN_HEADROOM_DEG=.05
MIN_FRACTIONAL_HEADROOM=.15
CLASSICAL_FILL=.80
REMAIN_DEG=.025
MIN_STEADY_ACCURACY=.60
MAX_EXCESS_NEGATIVE_SWITCH_EPISODES=.10
RESOURCE_MULT=1.10
RESOURCE_FLOOR_NM2_S=.12
CHATTER_FLOOR_NM=.006
JOINT_TOL_DEG=.10
BOOT_N=20000
BOOT_SEED=82096023
