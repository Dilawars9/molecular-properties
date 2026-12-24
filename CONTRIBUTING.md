# Editing a calculation

[Validation and export commands](VALIDATION.md) · [Code map](src/molprops/README.md) · [Reuse terms](LICENSE.md)

1. Preserve the chapter number, filename, figure path, prerequisite and previous/next links. Edit the standalone notebook. Rebuild its Markdown and figure with `python tools/chapters.py --run --only 14`, replacing 14 with the intended number. Inspect the resulting output, including the static figure.
2. State the physical model and supported domain before the equations. Give the array shapes and index order beside the contraction. Include a molecular case and a failing limit that would catch a sign, origin or normalization mistake. Keep the assertions outside the widget.
3. Edit the shared definition in the owning module and its notebook copies together. Retain old exports in `molprops.core` and `molprops`. For a new solver include convergence failure, zero or degenerate input and the smallest real molecular regression in `tests`.
4. Record DOI, precise table, conditions and source terms for data. Add a BibTeX entry for chapter DOIs. Identify model inputs separately from measurements. Preserve previously recorded failures and the reason for each numerical threshold.
5. Update [discovery tags](data/chapters.csv) and run `python tools/catalog.py --build`. Inspect changed anchors and numerical records before running `python tools/evidence.py --build`. A changed saved number requires scientific review. Record the reason in [the change log](CHANGELOG.md).
6. Run the validation commands with the [pinned environment](environments/README.md). Inspect the diff for unintended execution noise, local paths or credentials. Give the test environment and any checks still pending in the proposed change.
