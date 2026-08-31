"""Web acquisition control app for the Yeast Lifespan Machine.

A FastAPI application that recreates the tkinter acquisition GUI
(``interfaces/main_acquisition_gui.py``) as a webapp, living alongside the other
YLM APIs. It runs single-worker on an instrument PC and owns one live
``YlmExperiment`` (scope + stage + microfluidics + autofocus + device map); a
fully-mocked variant runs headlessly for demos.

See ``session.py`` for the single-owner-thread hardware model that every request
funnels through.
"""
