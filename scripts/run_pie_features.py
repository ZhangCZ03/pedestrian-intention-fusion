"""Keep CSV column-index types compatible with the supplied pose pickle schema."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd

# Pandas 3 changed automatic string-index inference. This affects schema
# comparisons, not feature values; keep the same source extraction configuration.
pd.options.future.infer_string = False

from fusion.pie_features import main

if __name__ == '__main__':
    main()
