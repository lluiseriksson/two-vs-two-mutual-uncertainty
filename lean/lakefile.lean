import Lake
open Lake DSL

package twoVsTwoUncertainty where
  moreLeanArgs := #["-DwarningAsError=true"]

@[default_target]
lean_lib TwoVsTwoUncertainty where
  roots := #[`TwoVsTwoUncertainty.Basic, `TwoVsTwoUncertainty.Audit]
