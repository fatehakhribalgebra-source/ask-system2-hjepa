# Third-party code for machine B (cloned into third_party/, gitignored)
git clone https://github.com/agentic-learning-ai-lab/temporal-straightening third_party/temporal-straightening   # @ 2c3c766
git -C third_party/temporal-straightening apply ../../scripts/runs_2026-12-02/patches/temporal-straightening_2c3c766.patch
git clone https://github.com/agentic-learning-ai-lab/adajepa third_party/adajepa   # @ 51d8665 (unmodified)
