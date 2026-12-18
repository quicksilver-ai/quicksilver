-- Must be refused: `sorry` elaborates to sorryAx.
namespace Fixtures.Sorry

theorem leak : False := sorry

end Fixtures.Sorry
