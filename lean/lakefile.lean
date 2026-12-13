import Lake
open Lake DSL

package «barthe-naor-minimal-projections» where
  leanOptions := #[
    ⟨`warningAsError, true⟩
  ]

@[default_target]
lean_lib «BartheNaorMinimalProjections» where
  roots := #[`BartheNaorMinimalProjections]
