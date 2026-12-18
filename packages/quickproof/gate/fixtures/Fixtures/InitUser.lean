-- Imports InitRuns, whose `initialize` is then a transitive import's. The test also replaces
-- InitRuns's built .olean with a symlink. The gate reads the import's own module list, so it
-- refuses the run either way, before the initializer can run.
import Fixtures.InitRuns

theorem Fixtures.InitUser.t : True := trivial
