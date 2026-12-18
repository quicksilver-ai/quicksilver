-- Must pass: `decide +kernel`, the per-shape proof style. No ofReduceBool, no added axiom.
namespace Fixtures.DecideKernel

theorem dk1 : (List.range 50).foldl (· + ·) 0 = 1225 := by decide +kernel
theorem dk2 : 2^20 % 7 = 4 := by decide +kernel

end Fixtures.DecideKernel
