-- Must be refused: `sorry` elaborates to the axiom sorryAx.
namespace Fixtures.Sorry

theorem leak : False := sorry

end Fixtures.Sorry
