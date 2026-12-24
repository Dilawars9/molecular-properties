# Designing a property comparison

[Exercises](../RESEARCH.md) · [Validation](../VALIDATION.md) · [Small signed comparison](../benchmarks/tensors/README.md)

**Example question.** If diffuse functions improve a dipole, do they also improve a polarizability? Agreement between programs establishes a common implementation target. Testing the physical prediction requires a separately justified reference at comparable conditions.

1. Write a hypothesis, observable, units, coordinate convention and acceptable numerical error. Decide in advance whether the estimand weights molecules or components equally. For an isotropic response use one third of the trace. Keep the tensor for debugging.
2. Assign complete chemical families to development or evaluation. Keep all conformers, mirrors, rotations, basis variants, methods and temperature rows for a molecule together. The public Chapter 60 groups and the two extra reserves are regression cases. For a future blind run have an independent curator withhold the reference for new families until the signed predictions and thresholds are recorded.
3. Freeze geometry, electronic state, basis contents, environment, solver settings, numerical differentiation scheme and failed-case policy. Record the input digest with every output. Include an intentionally wrong frame or basis in the tests and ensure the comparison rejects it.
4. Examine signed errors in physical units, maximum absolute errors and convergence counts before computing a mean. Report wall time with the hardware and thread count. Separate estimates of array storage from peak process memory. Preserve failures in the denominator and state how they affect the ranking.
5. For each molecule compute the paired change in absolute error. Average within the planned sampling unit first. Resample whole independent units with both methods retained. With very few families report individual changes and sensitivity to omitting each family. See [Chapter 59](../chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md) for a worked small-sample example.
6. Archive the raw predictions, signed reference values and code revision. For a measured reference give phase, temperature, uncertainty definition and exact table. Report the gap between clamped-nucleus and thermally averaged quantities separately.
