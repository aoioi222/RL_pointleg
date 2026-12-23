"""Default to the S2 mission; --manual retains the original wheel-leg keyboard demo."""
import sys


def main():
    if '--manual' in sys.argv[1:]:
        sys.argv.remove('--manual')
        from wheelleg_manual import main as run
    else:
        from sim2sim import main as run
    return run()


if __name__ == '__main__':
    raise SystemExit(main())
