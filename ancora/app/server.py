"""A small local web server for the app (Python standard library only, nothing to install).

The browser asks for JSON at /api/...; everything else is the page in static/ and the report figures.
It listens on 127.0.0.1 only, so nothing outside this computer can reach it.

    python -m ancora.app.server --port 8742        (run_app.sh does this after `source env.sh`)
"""
import argparse
import atexit
import json
import mimetypes
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import jobs, store

STATIC = os.path.join(os.path.dirname(__file__), "static")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("font/woff2", ".woff2")

worker = jobs.Worker()
pipeline = jobs.Pipeline(worker)
sims = jobs.Sims(worker, pipeline)


########################################################################################################################
#                                                    GET Addresses                                                     #
# ==================================================================================================================== #
#                   Runs, the scene and depth image of a run, replays, results, baselines, figures,                    #
#                   the plan of an experiment, job logs, and the status of live pokes and of the job                   #
########################################################################################################################
def api_get(path, q):
    one = lambda k, d=None: q.get(k, [d])[0]
    if path == "/api/runs":
        return store.runs()
    if path == "/api/scene":
        return store.scene(one("run"))
    if path == "/api/depth":
        return store.depth(one("run"))
    if path == "/api/replay":
        rid, seed, steps = one("run"), int(one("seed", 0)), int(one("steps", 10))
        return {p: store.replay(rid, p, seed, steps) for p in ("chosen", "random", "fixed", "chosen_shapes", "peek")}
    if path == "/api/results":
        return store.results()
    if path == "/api/baselines":
        return store.baselines()
    if path == "/api/figures":
        return store.figures()
    if path == "/api/presets":
        return jobs.PRESETS
    if path == "/api/tools":
        return [dict(id=k, title=t, cmds=[" ".join("python" if a == sys.executable else a for a in c) for c in cs])
                for k, (t, cs) in jobs.tools().items()]
    if path == "/api/plan":
        return jobs.plan(**experiment_args(json.loads(one("form", "{}"))))
    if path == "/api/jobs":
        return store.jobs()
    if path == "/api/log":
        return store.log(one("name"))
    if path == "/api/sim":
        st = sims.status(one("key"))
        return {**st, **store.sim_data(st["key"])} if st["state"] == "done" else st
    if path == "/api/status":
        return dict(job=pipeline.status(), simulating=sims.busy())
    raise KeyError(f"unknown address {path}")


def experiment_args(f):
    """The experiment form, with each value in its type."""
    return dict(name=str(f.get("name", "")), oracle=str(f.get("oracle", "controlled")), sigma=float(f.get("sigma", 0)),
                offgrid=bool(f.get("offgrid")), shifted=bool(f.get("shifted")), builds=int(f.get("builds", 4)),
                control=bool(f.get("control")), menu=f.get("menu") or None)


########################################################################################################################
#                                                    POST Addresses                                                    #
# ==================================================================================================================== #
#                          Start a live poke, an experiment or another job, or cancel the job                          #
########################################################################################################################
def api_post(path, body):
    if path == "/api/simulate":
        return sims.start(body["run"], int(body["poke"]), [int(k) for k in body["stiff"]])
    if path == "/api/experiment":
        return pipeline.experiment(experiment_args(body), sims.busy())
    if path == "/api/tool":
        return pipeline.tool(body["id"], sims.busy())
    if path == "/api/cancel":
        pipeline.cancel()
        return pipeline.status()
    raise KeyError(f"unknown address {path}")


########################################################################################################################
#                                                   Request Handler                                                    #
# ==================================================================================================================== #
#        /api/ addresses answer with JSON, /figures/ serves the report figures, and everything else is the page        #
#                                  Files are only served from inside their own folder                                  #
########################################################################################################################
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):          # keep the terminal quiet
        pass

    def send(self, code, data, kind="application/json"):
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def answer(self, fn):
        try:
            self.send(200, fn())
        except (KeyError, ValueError, RuntimeError, FileNotFoundError) as e:
            self.send(400, dict(error=str(e.args[0]) if e.args else type(e).__name__))
        except Exception as e:
            traceback.print_exc()
            self.send(500, dict(error=f"{type(e).__name__}: {e}"))

    def do_GET(self):
        u = urlparse(self.path)
        if u.path.startswith("/api/"):
            return self.answer(lambda: api_get(u.path, parse_qs(u.query)))
        if u.path.startswith("/figures/"):
            return self.file(store.FIGURES, u.path[len("/figures/"):])
        return self.file(STATIC, "index.html" if u.path in ("", "/") else u.path.lstrip("/"))

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        self.answer(lambda: api_post(u.path, body))

    def file(self, root, rel):
        path = os.path.realpath(os.path.join(root, rel))
        if not path.startswith(os.path.realpath(root) + os.sep) or not os.path.isfile(path):
            return self.send(404, dict(error="not found"))
        with open(path, "rb") as f:
            self.send(200, f.read(), mimetypes.guess_type(path)[0] or "application/octet-stream")


########################################################################################################################
#                                                   Start the Server                                                   #
# ==================================================================================================================== #
#                       Listens on 127.0.0.1 only, so nothing outside this computer can reach it                       #
#                                  Stops the GPU worker and any running job on exit                                   #
########################################################################################################################
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8742)
    a = ap.parse_args()
    atexit.register(worker.stop)
    atexit.register(pipeline.cancel)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"Ancora is open at  http://localhost:{a.port}   (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")


if __name__ == "__main__":
    main()
