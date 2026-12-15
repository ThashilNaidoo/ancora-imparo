"""Ancora, the app: one local web page that shows and runs the whole project.

  store.py   reads the results already on disk (plain numpy, no GPU)
  worker.py  the GPU half: settles twins and rolls out one poke when you ask to watch it
  jobs.py    runs the worker and the long pipeline jobs, one GPU user at a time
  server.py  a small web server (Python standard library only) that the browser talks to
  static/    the page itself: HTML, CSS and plain JavaScript, no frameworks

Start it with ./run_app.sh from Project/ancora.
"""
