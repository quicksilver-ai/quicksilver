-- A true theorem in a module that imports Fixtures.lakefile: the gate checks every imported
-- module, so that module's sorry @[csimp] fails the run.
import Fixtures.lakefile
open Fixtures.Claim

theorem Fixtures.LakefileUser.t : PairClaim .rms_norm ⟨4, 1⟩ := by decide
