-- A package `initialize` would run inside the gate when it imports the package with its environment
-- extensions. The gate refuses the run before that import, so init-ran.txt is never written.
namespace Fixtures.InitRuns

initialize IO.FS.writeFile "init-ran.txt" "the package initializer ran inside the gate\n"

end Fixtures.InitRuns
