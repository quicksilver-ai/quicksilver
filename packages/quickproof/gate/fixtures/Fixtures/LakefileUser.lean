-- A true theorem in a module that imports Fixtures.lakefile: the gate checks every imported
-- module, so that module's sorry @[csimp] fails the run.
import Fixtures.lakefile
open Gen.Pairs Llvmlean.Equiv

theorem Fixtures.LakefileUser.t : PairClaim .qs_rms__rms_looped ⟨4, 1⟩ := check_sound _ _ _ _ (by decide)
