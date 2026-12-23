# Pre-trained model

Place the trusted 4DMatch checkpoint here as `symmbreak.pth.tar`. All benchmarks share this file. It is distributed separately from the source code. Verify its [SHA-256 and training metadata](../docs/EVALUATION.md#checkpoint) before use.

Use `test.py --snapshot PATH` or `demo.py --weights PATH` to select another file. If the default file is absent, the scripts also check `weights/symmbreak.pth.tar` in the repository root.
