"""Checked restoration of legacy hooks, only in the R82 technical preflight."""
from pathlib import Path
import sys
import launch_r82

runner=launch_r82.runner
assert runner.sha(Path(runner.__file__))=='36f15a9d2894bb2de2049a2751f4e2993c3e520ae58b668ef8fb7093a19c6092'
if len(sys.argv)>1 and sys.argv[1]=='preflight':
    original_bind=runner.bind
    def preflight_rebind():
        legacy=sys.modules.get('r82_r79_frozen_link')
        if legacy is not None and (runner.q.ENV.step is legacy.env_step or runner.q.plant_env.rk4_step is legacy.step):
            assert runner.sha(Path(legacy.__file__))==runner.assets()['legacy_constant_actuator']
            assert runner.q.ENV.step is legacy.env_step and runner.q.plant_env.rk4_step is legacy.step
            assert legacy.ACTIVE.get() is None and runner.q.ACTIVE.get() is None
            runner.q.plain()
        return original_bind()
    runner.bind=preflight_rebind
if __name__=='__main__':runner.main()
