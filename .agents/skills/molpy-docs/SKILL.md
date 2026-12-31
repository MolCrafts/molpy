---
name: molpy-docs
description: >-
  Write or update the executable molpy manual, Python docstrings and rustdoc, and check them with
  the strict build. Use for pages under docs/, their entry in zensical.toml, figures, a public
  docstring or a Rust example.
---

# Document molpy

## Hard rules

- **The manual runs.** Every `python` block of a page is executed, from top to bottom in one
  namespace, against the current API. A block that cannot run in the docs environment starts
  with the comment `# docs: skip` and its reason.
- **Every page has a `nav` entry** in `zensical.toml`, added in the same change.
- **Figures come from real runs,** never from points typed by hand.
- **Tutorials and guides are prose:** the concept, why it matters, how it works, then code. No
  lists in place of an explanation, no announcements of future work.
- **Public Python** has type hints and a Google-style docstring with units and array shapes;
  **public Rust** has rustdoc with an example that runs.
- The first page is molpy; the manual then leads to the core. The other bindings are
  documented by their own tools.

## Steps

1. Find the page and its entry in `zensical.toml`. For a move, change the links to it too.
2. Write code blocks with `import molpy as mp`. Keep each page independent of the others.
3. Add a new public name to its page in `docs/api/`.
4. Check with `scripts/check.sh docs`; for rustdoc also `scripts/check.sh rustdoc`.
5. For a preview:

   ```bash
   DOCS_DIR="$PWD/docs" uv --directory molpy run --locked --extra doc zensical serve -f ../zensical.toml
   ```

## Gotchas

- The checks run a block in an empty temporary directory. A file must be made by an earlier
  block of the page or come from `mp.resources`.
- Helper modules of `molpy/examples/` can be imported in a block.
- A preview that looks right does not show that the strict build passes.
