"""Run inference and score each 4DMatch pair."""

from config import make_cfg

from symmbreak.engine.tester import main

if __name__ == "__main__":
    main(make_cfg())
