"""Allow ``python -m nilm``."""

import sys

from .cli import main

sys.exit(main())
