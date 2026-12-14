Study the following theory and write a cheatsheet to help a reader prepare for an exam on this theory. The exam asks whether proposed universally quantified identities follow from the assumptions displayed for that question. A proof or countermodel submission is not required.

The exam includes these question types:
- Basic laws: whether familiar identities, such as commutativity, associativity, or idempotence, hold for the original operation.
- Derived structure: identities involving explicitly defined unary or binary operations built from the original operation, including operation laws, preservation identities, and laws on their images.
- Added assumptions: whether an identity follows when additional universally quantified laws are imposed on the entire model alongside the base axioms.
- Axiom ablation: whether an identity follows when specified base axioms are omitted and only the remaining axioms may be used.
- Equational: whether other proposed equations between terms follow from the base axioms.

The following are example questions:

Basic laws:
```text
Does the following identity hold in every model satisfying the axioms?
(x * y) = (y * x)
```

Derived structure:
```text
Define u(x) = (x * x).
Does the following identity hold in every model satisfying the axioms?
u((x * y)) = (u(x) * u(y))
```

Added assumptions:
```text
Additional laws, imposed on the entire model (universally quantified):
(x * y) = (y * x)
Does the following identity hold in every model satisfying the axioms and the displayed additional laws?
((x * y) * z) = (x * (y * z))
```

Axiom ablation:
```text
For this question, do not assume A1; use only the remaining displayed base axioms.
Does the following identity hold in every model satisfying the remaining base axioms?
((x * x) * y) = (x * y)
```

Equational:
```text
Does the following identity hold in every model satisfying the axioms?
((x * y) * (z * x)) = (x * ((y * z) * x))
```

Theory:

<<theory>>
