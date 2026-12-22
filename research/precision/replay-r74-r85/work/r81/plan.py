"""Preregistered R81 settings and deterministic role labels. No data loaded."""
from itertools import product
from math import sqrt

KP=(64.,81.,100.,121.,144.); G=(.60,.80,1.00)
DOB={f'ct-k{int(k):03d}-g{round(g*100):03d}':(k,2*sqrt(k),g) for k,g in product(KP,G)}
SIGN={f'sign-s{round(s*1000):04d}':('sign',s,0.) for s in (.125,.25,.375,.5,.75,1.)}
PD={f'pd-k{int(k):03d}-d{int(d):02d}':('pd',float(k),float(d)) for k,d in ((16,4),(40,8),(80,12),(140,20))}
PROPOSALS=SIGN|PD
WEAK='ct-k064-g060';FULL_GAIN='ct-k064-g100';SIGN_BASE='sign-s1000'
SEEDS=(70101,70202,70303,70404,70505)
FIXED_GATE=(100,.5,0.,.010)  # ms, probed alpha, utility margin, slope width (degrees)
PROFILES=('native','band','lag20','both')
ROUTE_FLOOR_NM2_S=.10
CONTACT_CHATTER_FLOOR_NM=.005
EFFORT_RATIO=1.05
NONLEARNED_GUARD_TOL_DEG=.10
SHOULDER_DEV_TOL_DEG=.05
PRACTICAL_DEG=.025
DOSE_REL_TOL=.15
DOSE_ABS_FLOOR_NM2_S=2e-5
BOOTS=20000
BOOT_SEED=81081273
