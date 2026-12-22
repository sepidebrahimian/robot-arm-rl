"""One audit-verified import alias for the original R50 class; frozen files remain unchanged."""
from pathlib import Path
import run_r82 as runner

legacy=runner.b.r65.r50
assert runner.sha(Path(legacy.__file__))=='f9eaf29e01200263d2c62c644bb223d8f86e1c0170b957f73e8991b2293a6ea6'
assert runner.sha(runner.P/'ctrl82.py')=='4754e6ac03d0289c9fe20c8e47414c240fc89558a3c5ce8d7d916a665cfc4aea'
assert runner.sha(runner.P/'R82-protocol-frozen.zip')=='9f9be8d400979fa375658cc7f0856e64e38c4a82619fa9ed53a8b12e075f833a'
assert getattr(runner.b,'r50',legacy) is legacy
runner.b.r50=legacy
assert runner.m.estimator.__globals__['b'].r50.Scalar is legacy.Scalar
if __name__=='__main__':runner.main()
