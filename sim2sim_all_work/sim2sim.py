"""S2 by default; retain the existing point-foot policy validation CLI."""
from pathlib import Path
import sys


def main():
    args = sys.argv[1:]
    legacy = {'--task','--checkpoint','--command','--action-delay','--check-model','--multi-policy','--stepping-trace'}
    if '--manual' in args or ('--s2' not in args and any(a.split('=')[0] in legacy for a in args)):
        from pointleg_sim2sim import main as run
        if '--manual' in args:
            sys.argv.remove('--manual')
            if len(sys.argv) == 1:
                sys.argv.extend(['--multi-policy','--scene',str(Path(__file__).resolve().parent/'terrain/scene_terrain.xml')])
        return run()
    from s2_mujoco import main as run
    return run([a for a in args if a != '--s2'])


if __name__ == '__main__':
    raise SystemExit(main())
