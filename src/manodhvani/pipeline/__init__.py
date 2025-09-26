"""Audio analysis stages.

Each module owns one stage and loads its model lazily, so importing the package
costs nothing. `batch` and `live` compose the stages into the two pipelines the
API exposes.
"""
