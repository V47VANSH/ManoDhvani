"""Entry point for `streamlit run app.py`.

Streamlit runs the target file as a script rather than importing it, so the
dashboard itself lives in the package and this only forwards to it.
"""

from manodhvani.dashboard.app import main

main()
