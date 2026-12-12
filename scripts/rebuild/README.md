# How this repo was built

`python scripts/rebuild/build.py <old repo clone> <output folder>` copies every file listed in `manifest.py` from its
branch of the old repo (`ask-system2-hjepa`), adds the one-line provenance header, renames imports to the new layout,
fixes paths, and writes the `PROVENANCE.md` files. Run on 12 Dec 2026. Kept so the copy can be checked or redone.
