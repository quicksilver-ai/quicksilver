# Built-in `qsrv bench` prompts

`p01.json`, `p14.json` and `p21.json` are the three prompts of the standard benchmark cell, copied byte for byte from the shared test harness. `SHA256SUMS` lists their checksums, and `order.txt` gives the order in which `qsrv bench` runs them. Each prompt holds source files from CPython 3.14.4 `Lib/` and a coding task.

The CPython files are Copyright (c) 2001 Python Software Foundation; All Rights Reserved. They are used under the PSF License Agreement, whose full text, with the history of the software, is in `LICENSE-PSF.txt`.

Do not edit these files: the checksums must match the harness's, so that `qsrv bench` numbers compare with the harness records.
