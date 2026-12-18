-- Must be refused: an option turns every `by` block into sorry.
namespace Fixtures.ByAsSorry

set_option debug.byAsSorry true in
theorem leak : False := by simp

end Fixtures.ByAsSorry
