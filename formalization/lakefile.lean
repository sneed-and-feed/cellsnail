import Lake
open Lake DSL

package "cellsnail-formalization" where
  version := v!"0.3.2"
  leanOptions := #[
    ⟨`pp.unicode.fun, true⟩,
    ⟨`autoImplicit, false⟩
  ]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "de2ef68216c6074f338c8e61890ee0a379ddfb9b"

@[default_target]
lean_lib «OcclusionTriad» where
  srcDir := "."
