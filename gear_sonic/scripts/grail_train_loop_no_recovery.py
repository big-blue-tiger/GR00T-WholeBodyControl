"""Run or resume fixed-dataset BC with synchronous GR00T evaluation and TD scoring.

python -m gear_sonic.scripts.grail_train_loop_no_recovery --dry-run
python -m gear_sonic.scripts.grail_train_loop_no_recovery --init
python -m gear_sonic.scripts.grail_train_loop_no_recovery
"""

from gear_sonic.scripts import grail_train_loop as loop

DEFAULT_ROOT = loop.ROOT / "outputs/grail_lab100_10obj_100k_no_recovery"


def defaults():
    return dict(loop.defaults(), enable_recovery=False, demo_episodes=300)


def main():
    loop.main(default_root=DEFAULT_ROOT, base=defaults(), description=__doc__)


if __name__ == "__main__":
    main()
