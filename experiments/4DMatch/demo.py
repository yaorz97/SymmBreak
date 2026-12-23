"""Register two point clouds with the 4DMatch checkpoint."""

from config import make_cfg

from symmbreak.engine.demo import main

if __name__ == "__main__":
    main(make_cfg())
