"""FastAPI app: JSON API, SSE streams, and the HTML UI."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel
from sqlmodel import select
from sse_starlette.sse import EventSourceResponse

from automl.agents import coder
from automl.agents import experiments as experiment_agent
from automl.agents import goal as goal_agent
from automl.analysis import assistant
from automl.analysis import report as analysis_report
from automl.analysis import tools as analysis_tools
from automl.api import auth, service, streams
from automl.api.monitoring import render_metrics
from automl.core import users
from automl.core.config import get_settings
from automl.core.db import CodedAdapter, Dataset, DatasetStatus, Run, Study, init_db, session
from automl.core.failures import classify
from automl.core.schemas import (
    AdapterRequest,
    ChatRequest,
    DatasetCreate,
    DatasetRepair,
    ExperimentCreate,
    ModelConfig,
    SignIn,
    StudyCreate,
)
from automl.datasets import search as dataset_search
from automl.scheduler import Scheduler
from automl.training import generated
from automl.training.catalog import RTDETR_MODELS, TORCHVISION_MODELS, YOLO_MODELS
from automl.web import view as web_view

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s %(message)s"
)
log = logging.getLogger("automl.api")

scheduler: Scheduler | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global scheduler
    init_db()
    settings = get_settings()
    scheduler = Scheduler()
    scheduler.start()
    coder.recover()
    goal_agent.recover()
    if get_settings().auth and not users.has_admin():
        log.warning("sign-in is on but there is no admin yet: automl user add NAME --role admin")
    log.info(
        "AutoMl up | profile=%s backend=%s concurrency=%d",
        settings.profile_name,
        scheduler.backend.name,
        scheduler.profile.concurrency,
    )
    yield
    scheduler.stop()


app = FastAPI(
    title="AutoMl", version="0.1.0", lifespan=lifespan, dependencies=[Depends(auth.authenticate)]
)
app.add_exception_handler(auth.SignInRequired, auth.sign_in_required_handler)
templates = Jinja2Templates(directory=str(get_settings().root / "automl" / "web" / "templates"))
web_view.register(templates.env)


def _sched() -> Scheduler:
    if scheduler is None:
        raise HTTPException(503, "scheduler not started")
    return scheduler


# ---- health / introspection ---------------------------------------------
@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(render_metrics(scheduler), headers={"Content-Type": CONTENT_TYPE_LATEST})


@app.get("/healthz")
def healthz():
    s = _sched()
    cap = s.last_capacity
    return {
        "ok": True,
        "pid": os.getpid(),
        "profile": get_settings().profile_name,
        "backend": s.backend.name,
        "concurrency": s.profile.concurrency,
        "capacity": None
        if cap is None
        else {
            "free": cap.free_slots,
            "total": cap.total_slots,
            "foreign_usage": cap.foreign_usage,
        },
        "scheduler_error": s.last_error,
    }


@app.post("/admin/setup", dependencies=[Depends(auth.require_admin)])
def admin_setup(force: bool = False):
    """Run the one-time in-pod dependency install. Safe to call repeatedly."""
    s = _sched()
    backend = s.backend
    if not hasattr(backend, "ensure_setup"):
        return {"skipped": f"backend {backend.name} needs no setup"}
    try:
        return {"ok": True, "output": backend.ensure_setup(force=force)}
    except Exception as exc:
        raise HTTPException(500, f"setup failed: {exc}") from exc


# ---- sign-in ----------------------------------------------------------------
@app.post("/auth/token")
def create_token(payload: SignIn):
    """Exchange a username and password for a bearer token (shown once)."""
    if not auth.enabled():
        raise HTTPException(404, "sign-in is turned off on this server (AUTOML_AUTH)")
    try:
        token, row, user = users.sign_in(payload.username, payload.password, payload.label)
    except users.UserError as exc:
        raise HTTPException(401, str(exc)) from exc
    return {"token": token, "token_type": "bearer", "username": user.username,
            "role": user.role, "expires_at": row.expires_at}


@app.get("/auth/me")
def who_am_i(request: Request):
    me = auth.current(request)
    if me is None:
        return {"auth": auth.enabled(), "username": None, "role": "admin"}
    return {"auth": True, "username": me.username, "role": me.role}


@app.post("/auth/logout")
def sign_out(request: Request):
    """Revoke the token this request used."""
    me = auth.current(request)
    if me is not None:
        users.revoke(me.token_id)
    response = JSONResponse({"signed_out": me is not None})
    response.delete_cookie(auth.COOKIE)
    return response


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request, next: str = "/", error: str | None = None):
    if not auth.enabled():
        return RedirectResponse(auth.safe_next(next), status_code=303)
    return templates.TemplateResponse(
        request, "login.html", {"next": auth.safe_next(next), "error": error, "nav": None}
    )


@app.post("/ui/login")
def ui_login(request: Request, username: str = Form(...), password: str = Form(...), next: str = Form("/")):
    target = auth.safe_next(next)
    if not auth.enabled():
        return RedirectResponse(target, status_code=303)
    try:
        token, _row, _user = users.sign_in(username, password, "web")
    except users.UserError as exc:
        return RedirectResponse(f"/login?next={quote(target)}&error={quote(str(exc))}", status_code=303)
    response = RedirectResponse(target, status_code=303)
    response.set_cookie(
        auth.COOKIE, token, httponly=True, samesite="strict",
        secure=request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https",
        max_age=get_settings().token_days * 86400,
    )
    return response


@app.post("/ui/logout")
def ui_logout(request: Request):
    me = auth.current(request)
    if me is not None:
        users.revoke(me.token_id)
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(auth.COOKIE)
    return response


# ---- HTML pages -----------------------------------------------------------
# Declared before the parameterised JSON routes: FastAPI matches in order, so
# /studies/{study_id} would otherwise swallow /studies/new and fail to parse
# "new" as an int.
@app.get("/", response_class=HTMLResponse)
def studies_page(request: Request):
    """Landing page: pick a study, or create one."""
    return templates.TemplateResponse(
        request,
        "studies.html",
        {"summaries": service.study_summaries(), "goals": goal_agent.by_study(),
         "health": healthz(), "nav": "studies"},
    )


@app.get("/monitoring", response_class=HTMLResponse)
def monitoring_page(request: Request):
    return templates.TemplateResponse(
        request,
        "monitoring.html",
        {
            "nav": "monitoring",
            "health": healthz(),
            "snap": service.monitoring_snapshot(),
            "grafana_url": str(request.url.replace(port=3000, path="/d/automl-overview", query="")),
            "prometheus_url": str(request.url.replace(port=9090, path="/", query="")),
        },
    )


@app.get("/studies/new", response_class=HTMLResponse)
def new_study_page(request: Request, error: str | None = None):
    with session() as s:
        datasets = s.exec(
            select(Dataset).where(Dataset.status == DatasetStatus.ready).order_by(Dataset.id.desc())
        ).all()
    return templates.TemplateResponse(
        request,
        "new_study.html",
        {"datasets": datasets, "health": healthz(), "error": error, "nav": "studies"},
    )


@app.get("/datasets/view", response_class=HTMLResponse)
def datasets_page(request: Request):
    with session() as s:
        datasets = s.exec(select(Dataset).order_by(Dataset.id.desc())).all()
    return templates.TemplateResponse(
        request,
        "datasets.html",
        {"datasets": datasets, "health": healthz(), "nav": "datasets"},
    )


@app.get("/datasets/{dataset_id}/sample.jpg")
def dataset_sample_image(dataset_id: int):
    """A small sample image from the dataset, made the first time a page shows it."""
    from automl.web import samples

    path = samples.thumb_file(dataset_id)
    if path is None:  # nobody has shown this dataset yet: make it now
        with session() as s:
            dataset = s.get(Dataset, dataset_id)
        if dataset is not None and samples.sample(dataset):
            path = samples.thumb_file(dataset_id)
    if path is None:
        raise HTTPException(404, "no sample image for this dataset yet")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


# ---- datasets ------------------------------------------------------------
@app.post("/datasets")
def create_dataset(payload: DatasetCreate):
    ds = service.register_dataset(payload.url, payload.source)
    return {"id": ds.id, "status": ds.status, "url": ds.url, "source": ds.source}


@app.get("/datasets")
def list_datasets():
    with session() as s:
        return [
            {
                "id": d.id,
                "url": d.url,
                "source": d.source,
                "status": d.status,
                "n_classes": d.n_classes,
                "error": d.error,
                **_dataset_extras(d),
            }
            for d in s.exec(select(Dataset).order_by(Dataset.id.desc())).all()
        ]


def _dataset_extras(d) -> dict:
    """Fields the web pages show and the app needs too: a readable name, a sample
    image with its boxes, and a plain problem when it failed."""
    from automl.web import samples

    problem = web_view.dataset_problem(d.error) if d.error else None
    return {
        "name": web_view.dataset_name(d),
        "status_text": web_view.dataset_word(d.status)[0],
        "class_names": d.class_names,
        "sample": samples.sample(d),
        "problem": {"message": problem[0], "hint": problem[1]} if problem else None,
    }


def _phase(dataset, runs, goal) -> dict:
    text, tone = web_view.study_phase(dataset, runs, goal)
    return {"text": text, "tone": tone}


@app.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: int):
    with session() as s:
        d = s.get(Dataset, dataset_id)
        if not d:
            raise HTTPException(404, "no such dataset")
        return {
            "id": d.id,
            "url": d.url,
            "source": d.source,
            "status": d.status,
            "path": d.path,
            "n_classes": d.n_classes,
            "class_names": d.class_names,
            "stats": d.stats,
            "error": d.error,
            **_dataset_extras(d),
        }


# ---- studies -------------------------------------------------------------
@app.post("/studies")
def create_study(payload: StudyCreate):
    try:
        study = service.create_study(payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"id": study.id, "name": study.name, "status": study.status}


# ---- goal to study ---------------------------------------------------------
@app.post("/datasets/search")
def search_datasets(payload: dataset_search.SearchRequest) -> dataset_search.SearchResult:
    """Find public detection datasets for a goal. Nothing is downloaded."""
    try:
        return dataset_search.search(payload)
    except dataset_search.SearchError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/studies/from-goal", status_code=201)
def create_study_from_goal(payload: goal_agent.GoalStudyCreate):
    """Create a study on the chosen candidate; an experiment plan follows in the background."""
    try:
        study = goal_agent.create(payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"id": study.id, "name": study.name, "status": study.status,
            "goal": goal_agent.to_json(goal_agent.get(study.id))}


def _goal_or_404(study_id: int):
    row = goal_agent.get(study_id)
    if row is None:
        raise HTTPException(404, "this study wasn't created from a goal")
    return row


@app.get("/studies/{study_id}/goal")
def get_study_goal(study_id: int):
    return goal_agent.to_json(_goal_or_404(study_id))


@app.post("/studies/{study_id}/goal/plan", status_code=202)
def replan_study_goal(study_id: int):
    _goal_or_404(study_id)
    try:
        return goal_agent.to_json(goal_agent.replan(study_id))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/studies/{study_id}/goal/queue")
def queue_study_goal(study_id: int):
    _goal_or_404(study_id)
    try:
        runs = goal_agent.queue(study_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"created": [{"id": r.id, "name": r.name, "model": r.model} for r in runs]}


@app.get("/studies")
def list_studies():
    from automl.web import samples

    goals = goal_agent.by_study()
    out = []
    for row in service.study_summaries():
        st, ds = row["study"], row["dataset"]
        goal = goals.get(st.id)
        text, tone = web_view.study_phase(ds, [], goal, counts=row["counts"])
        sample = samples.sample(ds)
        out.append(
            {
                "id": st.id,
                "name": st.name,
                "status": st.status,
                "dataset_id": st.dataset_id,
                "runs": row["n_experiments"],
                "created_at": st.created_at,
                "phase": {"text": text, "tone": tone},
                "counts": row["counts"],
                "best_map50_95": row["best_map50_95"],
                "best_name": row["best_name"],
                "dataset_name": web_view.dataset_name(ds) if ds else None,
                "sample_image": sample["image"] if sample else None,
                "from_goal": goal is not None,
            }
        )
    return out


@app.get("/goals")
def list_goals(limit: int = 8):
    """Goals started most recently, newest first, for the app's Agent screen."""
    from automl.web import samples

    rows = goal_agent.recent(max(1, min(limit, 50)))
    out = []
    with session() as s:
        for g in rows:
            study = s.get(Study, g.study_id)
            ds = s.get(Dataset, study.dataset_id) if study else None
            sample = samples.sample(ds)
            out.append({
                **goal_agent.to_json(g),
                "created_at": g.created_at,
                "study_name": study.name if study else None,
                "dataset_status": ds.status if ds else None,
                "sample_image": sample["image"] if sample else None,
                "status_text": GOAL_WORDS.get(g.status.value, g.status.value),
            })
    return out


GOAL_WORDS = {
    "waiting_for_dataset": "Downloading the dataset",
    "planning": "Drafting experiments",
    "ready": "Plan ready to review",
    "queued": "Queued",
    "failed": "Failed",
}


@app.get("/studies/{study_id}")
def get_study(study_id: int):
    try:
        detail = service.study_detail(study_id, _sched().queue_positions())
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    st, ds = detail["study"], detail["dataset"]
    goal = goal_agent.to_json(goal_agent.get(study_id))
    return {
        "study": {"id": st.id, "name": st.name, "status": st.status},
        "dataset": {"id": ds.id, "url": ds.url, "status": ds.status, "stats": ds.stats,
                    "n_classes": ds.n_classes, "error": ds.error, **_dataset_extras(ds)}
        if ds
        else None,
        "runs": [_run_summary(r) for r in detail["runs"]],
        "leaderboard": [r.model_dump() for r in detail["leaderboard"]],
        "goal": goal,
        "phase": _phase(ds, detail["runs"], goal),
        # Failed runs grouped by cause, as the study page shows them. Retried runs are left out.
        "failure_groups": [
            {"kind": g["kind"], "message": g["message"], "hint": g["hint"],
             "run_ids": [r.id for r in g["runs"]], "retryable": g["kind"] != "cancelled"}
            for g in web_view.failure_groups(detail["runs"])
        ],
    }


def _run_summary(r) -> dict:
    d = classify(r.error) if r.error else None
    return {
        "id": r.id,
        "name": r.name,
        "model": r.model,
        "state": r.state,
        "state_text": web_view.run_word(r.state),
        "epochs_done": r.epochs_done,
        "epochs": (r.config or {}).get("train_args", {}).get("epochs"),
        "error": r.error,
        "diagnosis": {"kind": d.kind, "message": d.message, "hint": d.hint} if d else None,
        "retried_as": (r.config or {}).get("retried_as"),
    }


@app.post("/studies/{study_id}/experiments")
def add_experiments(study_id: int, payload: ExperimentCreate):
    """Queue more experiments against a study's existing dataset."""
    try:
        runs = service.add_experiments(study_id, payload.models)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"created": [{"id": r.id, "name": r.name, "model": r.model} for r in runs]}


@app.post("/studies/{study_id}/experiment-plan")
def prepare_experiments(
    study_id: int, payload: experiment_agent.PlanRequest
) -> experiment_agent.ExperimentPlan:
    """Prepare a plan for review before submitting it to the experiment queue."""
    with session() as s:
        study = s.get(Study, study_id)
        if study is None:
            raise HTTPException(404, "no such study")
        dataset = s.get(Dataset, study.dataset_id)
        if dataset is None or dataset.status != DatasetStatus.ready:
            raise HTTPException(409, "the study's dataset must be ready before planning experiments")
    try:
        return experiment_agent.prepare(dataset, payload.goal)
    except assistant.AssistantUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/studies/{study_id}/leaderboard")
def get_leaderboard(study_id: int):
    return [r.model_dump() for r in service.leaderboard(study_id, _sched().queue_positions())]


@app.get("/studies/{study_id}/report")
def get_report(study_id: int):
    """Deterministic study report: every number comes from the database."""
    try:
        rep = analysis_report.build(study_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {
        "study_id": rep.study_id,
        "study_name": rep.study_name,
        "findings": [
            {"kind": f.kind, "title": f.title, "detail": f.detail} for f in rep.findings
        ],
        "leaderboard": rep.leaderboard,
        "dataset": rep.dataset,
        "state": rep.state,
        "convergence": {
            str(rid): {
                "verdict": c.verdict,
                "detail": c.detail,
                "best_epoch": c.best_epoch,
                "best_value": c.best_value,
                "final_value": c.final_value,
                "epochs_past_best": c.epochs_past_best,
                "notes": c.notes,
            }
            for rid, c in rep.convergence.items()
        },
    }


@app.get("/assistant/status")
def assistant_status():
    """Whether the v2 assistant can run, and why not if it cannot."""
    ok, why = assistant.available()
    return {"available": ok, "detail": why, "model": get_settings().llm_model}


@app.get("/assistant/models")
def assistant_models():
    """Models the configured key can actually use, from the provider itself."""
    try:
        return {"models": assistant.list_models()}
    except assistant.AssistantUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/studies/{study_id}/chat")
def study_chat(study_id: int, payload: ChatRequest):
    """Ask about one study. Numbers come from tools; the reply lists which."""
    with session() as s:
        if not s.get(Study, study_id):
            raise HTTPException(404, "no such study")
    try:
        answer = assistant.ask(
            study_id,
            payload.question,
            [t.model_dump() for t in payload.history],
        )
    except assistant.AssistantUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return {
        "answer": answer.text,
        "model": answer.model,
        "steps": answer.steps,
        "tool_calls": [
            {"name": c.name, "arguments": c.arguments, "ok": c.ok, "error": c.error}
            for c in answer.tool_calls
        ],
    }


@app.get("/studies/{study_id}/compare")
def compare(study_id: int, a: int, b: int):
    """Metric deltas, the argument diff, and per-class movement between two runs."""
    try:
        return analysis_tools.compare_runs(a, b)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/runs/{run_id}/convergence")
def run_convergence(run_id: int):
    c = analysis_tools.convergence(run_id)
    return {
        "run_id": c.run_id,
        "epochs": c.epochs,
        "verdict": c.verdict,
        "detail": c.detail,
        "best_epoch": c.best_epoch,
        "best_value": c.best_value,
        "final_value": c.final_value,
        "epochs_past_best": c.epochs_past_best,
        "notes": c.notes,
    }


@app.post("/studies/{study_id}/cancel")
def cancel_study(study_id: int):
    return {"cancelled": _sched().cancel_study(study_id)}


class RetryRequest(BaseModel):
    run_ids: list[int] | None = None


@app.post("/studies/{study_id}/retry")
def retry_failed_runs(study_id: int, payload: RetryRequest | None = None):
    """Queue fresh copies of failed runs (all of them, or just run_ids)."""
    try:
        runs = service.retry_failed(study_id, payload.run_ids if payload else None)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"created": [{"id": r.id, "name": r.name, "model": r.model} for r in runs]}


@app.post("/ui/studies/{study_id}/cancel")
def ui_cancel_study(study_id: int):
    _sched().cancel_study(study_id)
    return RedirectResponse(f"/studies/{study_id}/view", status_code=303)


@app.post("/ui/studies/{study_id}/retry")
def ui_retry_failed_runs(study_id: int, run_ids: str = Form("")):
    ids = [int(x) for x in run_ids.split(",") if x.strip().isdigit()] or None
    try:
        service.retry_failed(study_id, ids)
    except ValueError as exc:
        return RedirectResponse(f"/studies/{study_id}/view?error={quote(str(exc))}", status_code=303)
    return RedirectResponse(f"/studies/{study_id}/view", status_code=303)


# ---- runs ----------------------------------------------------------------
@app.get("/runs/{run_id}")
def get_run(run_id: int):
    try:
        d = service.run_detail(run_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    r = d["run"]
    diag = d["diagnosis"]
    return {
        "id": r.id,
        "study_id": r.study_id,
        "name": r.name,
        "model": r.model,
        "state": r.state,
        "config": r.config,
        "epochs_done": r.epochs_done,
        "error": r.error,
        "diagnosis": {"kind": diag.kind, "message": diag.message, "hint": diag.hint}
        if diag
        else None,
        "metrics": {
            "map50": r.map50,
            "map50_95": r.map50_95,
            "precision": r.precision,
            "recall": r.recall,
            "params": r.params,
            "gflops": r.gflops,
            "best_epoch": r.best_epoch,
            "train_seconds": r.train_seconds,
        },
        "per_class": d["per_class"],
        "provenance": d["provenance"],
        "resolved_args": d["resolved_args"],
        "artifacts": [a["path"] for a in d["artifacts"]],
        "summary": d["summary"] or None,
    }


def _safe_run_file(run_id: int, rel: str) -> Path:
    """Resolve a path inside one run directory, refusing anything outside it.

    These paths come from URLs, so '..' and absolute paths must not escape the
    run directory into the rest of the host filesystem.
    """
    with session() as s:
        run = s.get(Run, run_id)
        if not run:
            raise HTTPException(404, "no such run")
    base = run.dir().resolve()
    target = (base / rel).resolve()
    if not str(target).startswith(str(base) + "/"):
        raise HTTPException(400, "path escapes the run directory")
    if not target.is_file():
        raise HTTPException(404, "no such artifact")
    return target


@app.get("/runs/{run_id}/artifacts")
def list_run_artifacts(run_id: int):
    try:
        d = service.run_detail(run_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"artifacts": d["artifacts"]}


@app.get("/runs/{run_id}/artifact")
def get_run_artifact(run_id: int, path: str):
    """Serve a plot or image grid Ultralytics already wrote for this run."""
    return FileResponse(_safe_run_file(run_id, path))


@app.get("/runs/{run_id}/weights")
def download_weights(run_id: int):
    with session() as s:
        run = s.get(Run, run_id)
        if not run:
            raise HTTPException(404, "no such run")
    path = service.best_weights(run)
    if not path:
        raise HTTPException(404, "no best.pt for this run yet")
    return FileResponse(path, filename=f"{run.name}-best.pt", media_type="application/octet-stream")


@app.post("/runs/{run_id}/cancel")
def cancel_run(run_id: int):
    if not _sched().cancel_run(run_id):
        raise HTTPException(409, "run already finished or does not exist")
    return {"cancelled": run_id}


@app.get("/runs/{run_id}/logs")
def get_logs(run_id: int, tail: int = 500):
    with session() as s:
        r = s.get(Run, run_id)
        if not r:
            raise HTTPException(404, "no such run")
    if not r.log_path.exists():
        return {"lines": []}
    lines = r.log_path.read_text(errors="replace").splitlines()
    return {"lines": lines[-tail:]}


@app.get("/runs/{run_id}/events")
def get_events(run_id: int):
    """Full metric history, for a page load before the SSE stream attaches."""
    with session() as s:
        r = s.get(Run, run_id)
        if not r:
            raise HTTPException(404, "no such run")
    if not r.events_path.exists():
        return {"events": []}
    out = []
    for line in r.events_path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return {"events": out}


@app.get("/runs/{run_id}/logs/stream")
async def stream_logs(run_id: int):
    return EventSourceResponse(streams.log_events(run_id))


@app.get("/runs/{run_id}/metrics/stream")
async def stream_metrics(run_id: int):
    return EventSourceResponse(streams.metric_events(run_id))


# ---- HTML UI -------------------------------------------------------------
@app.post("/ui/studies")
def ui_create_study(
    name: str = Form(...),
    dataset_url: str = Form(""),
    dataset_id: str = Form(""),
):
    """Create an empty study. Experiments are added from the study page."""
    try:
        study = service.create_study(
            StudyCreate(
                name=name,
                dataset_id=int(dataset_id) if dataset_id.strip() else None,
                dataset=DatasetCreate(url=dataset_url.strip()) if dataset_url.strip() else None,
            )
        )
    except ValueError as exc:
        return RedirectResponse(
            f"/studies/new?error={quote(str(exc))}", status_code=303
        )
    return RedirectResponse(f"/studies/{study.id}/view", status_code=303)


@app.get("/agent", response_class=HTMLResponse)
def agent_view(request: Request, goal: str = "", error: str | None = None):
    """Describe a goal, see sample images from matching datasets, start a study on one."""
    result, problem = None, error
    if goal.strip():
        try:
            result = dataset_search.search(dataset_search.SearchRequest(goal=goal))
        except dataset_search.SearchError as exc:
            problem = str(exc)
        except ValueError:
            problem = "Describe the goal in 3 to 500 characters."
    return templates.TemplateResponse(request, "agent.html", {
        "goal": goal, "result": result, "error": problem, "nav": "agent", "health": healthz(),
        "recent": goal_agent.recent(),
    })


@app.get("/find")
def find_view(request: Request):
    """The first version of the agent page lived here."""
    query = f"?{request.url.query}" if request.url.query else ""
    return RedirectResponse(f"/agent{query}", status_code=308)


@app.post("/ui/studies/from-goal")
def ui_create_study_from_goal(
    goal: str = Form(...),
    url: str = Form(...),
    title: str = Form(""),
    source: str = Form(""),
    license: str = Form(""),
    classes: str = Form(""),
    images: str = Form(""),
    auto_queue: str = Form(""),
):
    try:
        study = goal_agent.create(goal_agent.GoalStudyCreate(
            goal=goal, auto_queue=auto_queue == "on",
            candidate=goal_agent.GoalCandidate(
                url=url, title=title or None, source=source or None, license=license or None,
                classes=[c for c in classes.split("\n") if c.strip()][:200],
                images=int(images) if images.isdigit() else None,
            ),
        ))
    except ValueError as exc:
        return RedirectResponse(f"/agent?goal={quote(goal)}&error={quote(str(exc))}", status_code=303)
    return RedirectResponse(f"/studies/{study.id}/view", status_code=303)


@app.post("/ui/studies/{study_id}/goal/{action}")
def ui_study_goal(study_id: int, action: str):
    _goal_or_404(study_id)
    try:
        if action == "queue":
            goal_agent.queue(study_id)
        elif action == "plan":
            goal_agent.replan(study_id)
        else:
            raise HTTPException(404, "unknown action")
    except (ValueError, LookupError) as exc:
        return RedirectResponse(f"/studies/{study_id}/view?error={quote(str(exc))}", status_code=303)
    return RedirectResponse(f"/studies/{study_id}/view", status_code=303)


def _opt_float(raw: str) -> float | None:
    try:
        return float(raw) if raw.strip() else None
    except ValueError:
        return None


@app.get("/training/models")
def training_models():
    """Capabilities without importing GPU libraries in the control plane."""
    return {
        "tasks": ["object_detection"],
        "engines": [
            {"name": "ultralytics", "task": "object_detection",
             "models": [*YOLO_MODELS, *RTDETR_MODELS],
             "families": ["yolo", "rtdetr"], "custom_architectures": True},
            {"name": "torchvision", "task": "object_detection",
             "models": list(TORCHVISION_MODELS), "custom_architectures": False},
            {"name": "generated", "task": "object_detection",
             "models": sorted(generated.approved()), "custom_architectures": True},
        ],
    }


@app.post("/ui/studies/{study_id}/experiments")
def ui_add_experiments(
    request: Request,
    study_id: int,
    models: str = Form(...),
    epochs: int = Form(50),
    imgsz: int = Form(640),
    pretrained: str = Form("on"),
    batch: str = Form(""),
    optimizer: str = Form(""),
    lr0: str = Form(""),
    patience: str = Form(""),
    seed: str = Form(""),
    mosaic: str = Form(""),
    mixup: str = Form(""),
    cos_lr: str = Form(""),
):
    """Form handler. `models` is comma or newline separated; one experiment each.

    Blank advanced fields are omitted entirely rather than sent as defaults, so
    Ultralytics' own defaults apply and the resolved args stay honest.
    """
    wanted = [m.strip() for m in models.replace("\n", ",").split(",") if m.strip()]
    if not wanted:
        raise HTTPException(400, "list at least one model")

    extra: dict[str, object] = {}
    if optimizer.strip():
        extra["optimizer"] = optimizer.strip()
    for field, raw in (("lr0", lr0), ("mosaic", mosaic), ("mixup", mixup)):
        value = _opt_float(raw)
        if value is not None:
            extra[field] = value
    for field, raw in (("patience", patience), ("seed", seed)):
        if raw.strip().isdigit():
            extra[field] = int(raw.strip())
    if cos_lr == "on":
        extra["cos_lr"] = True

    batch_value = int(batch) if batch.strip().isdigit() else None
    try:
        service.add_experiments(
            study_id,
            [
                ModelConfig(
                    model=m,
                    epochs=epochs,
                    imgsz=imgsz,
                    batch=batch_value,
                    pretrained=(pretrained == "on"),
                    args=extra,
                )
                for m in wanted
            ],
        )
    except ValueError as exc:
        if "application/json" in request.headers.get("accept", ""):
            return JSONResponse({"detail": str(exc)}, status_code=400)
        return RedirectResponse(
            f"/studies/{study_id}/view?error={quote(str(exc))}", status_code=303
        )
    if "application/json" in request.headers.get("accept", ""):
        return JSONResponse({"url": f"/studies/{study_id}/view"})
    return RedirectResponse(f"/studies/{study_id}/view", status_code=303)


def _study_dataset(study_id: int):
    with session() as s:
        study = s.get(Study, study_id)
        return s.get(Dataset, study.dataset_id) if study else None


@app.get("/studies/{study_id}/report/view", response_class=HTMLResponse)
def report_view(request: Request, study_id: int):
    try:
        rep = analysis_report.build(study_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    ok, why = assistant.available()
    return templates.TemplateResponse(
        request,
        "report.html",
        {
            "rep": rep,
            "dataset_row": _study_dataset(study_id),
            "health": healthz(),
            "nav": "studies",
            "assistant_ok": ok,
            "assistant_detail": why,
            "assistant_model": get_settings().llm_model,
        },
    )


def _model_groups() -> dict[str, list[str]]:
    groups = {"YOLO": list(YOLO_MODELS), "RT-DETR": list(RTDETR_MODELS),
              "Torchvision": list(TORCHVISION_MODELS)}
    approved = sorted(generated.approved())
    if approved:
        groups["Generated (approved)"] = approved
    return groups


def _adapter_json(adapter: CodedAdapter, with_code: bool = True) -> dict:
    return {
        "id": adapter.id,
        "model": adapter.model,
        "description": adapter.description,
        "study_id": adapter.study_id,
        "status": adapter.status.value,
        "summary": adapter.summary,
        "weights_url": adapter.weights_url,
        "code_sha256": adapter.code_sha256,
        "error": adapter.error,
        "created_at": adapter.created_at,
        "decided_at": adapter.decided_at,
        "attempts": [
            {k: v for k, v in attempt.items() if k != "reply"} for attempt in adapter.attempts
        ],
        **({"code": coder.code_of(adapter)} if with_code else {}),
    }


def _get_adapter(adapter_id: int) -> CodedAdapter:
    with session() as s:
        adapter = s.get(CodedAdapter, adapter_id)
    if adapter is None:
        raise HTTPException(404, "no such adapter")
    return adapter


@app.post("/studies/{study_id}/adapters", status_code=202)
def request_adapter(study_id: int, payload: AdapterRequest):
    """Ask the coding agent for a model that is not in the catalog."""
    try:
        adapter = coder.request(study_id, payload.model, payload.description)
    except coder.CoderError as exc:
        raise HTTPException(400, str(exc)) from exc
    except assistant.AssistantUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return _adapter_json(adapter, with_code=False)


@app.get("/studies/{study_id}/adapters")
def list_study_adapters(study_id: int):
    """The generated models requested in one study, newest first, without code."""
    with session() as s:
        if s.get(Study, study_id) is None:
            raise HTTPException(404, "no such study")
        rows = s.exec(
            select(CodedAdapter).where(CodedAdapter.study_id == study_id).order_by(CodedAdapter.id.desc())
        ).all()
    return [_adapter_json(a, with_code=False) for a in rows]


@app.get("/adapters/{adapter_id}")
def get_adapter(adapter_id: int):
    return _adapter_json(_get_adapter(adapter_id))


@app.post("/adapters/{adapter_id}/approve", dependencies=[Depends(auth.require_admin)])
def approve_adapter(adapter_id: int):
    """Register a smoke-tested adapter so experiments can use its model."""
    _get_adapter(adapter_id)
    try:
        return _adapter_json(coder.approve(adapter_id), with_code=False)
    except coder.CoderError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/adapters/{adapter_id}/reject", dependencies=[Depends(auth.require_admin)])
def reject_adapter(adapter_id: int):
    _get_adapter(adapter_id)
    try:
        return _adapter_json(coder.reject(adapter_id), with_code=False)
    except coder.CoderError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/ui/studies/{study_id}/adapters")
def ui_request_adapter(study_id: int, model: str = Form(...), description: str = Form(...)):
    try:
        coder.request(study_id, model, description)
    except (coder.CoderError, assistant.AssistantUnavailable) as exc:
        return RedirectResponse(f"/studies/{study_id}/view?error={quote(str(exc))}", status_code=303)
    return RedirectResponse(f"/studies/{study_id}/view#adapters", status_code=303)


@app.post("/ui/adapters/{adapter_id}/{decision}", dependencies=[Depends(auth.require_admin)])
def ui_decide_adapter(adapter_id: int, decision: str):
    adapter = _get_adapter(adapter_id)
    if decision not in ("approve", "reject"):
        raise HTTPException(404, "unknown decision")
    try:
        (coder.approve if decision == "approve" else coder.reject)(adapter_id)
    except coder.CoderError as exc:
        return RedirectResponse(
            f"/studies/{adapter.study_id}/view?error={quote(str(exc))}", status_code=303
        )
    return RedirectResponse(f"/studies/{adapter.study_id}/view#adapters", status_code=303)


@app.get("/studies/{study_id}/view", response_class=HTMLResponse)
def study_view(request: Request, study_id: int, error: str | None = None):
    try:
        detail = service.study_detail(study_id, _sched().queue_positions())
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return templates.TemplateResponse(
        request,
        "study.html",
        {**detail, "health": healthz(), "error": error, "nav": "studies",
         "model_groups": _model_groups(),
         "goal": goal_agent.to_json(goal_agent.get(study_id)),
         "adapters": [_adapter_json(a) for a in coder.for_study(study_id)]},
    )


@app.get("/studies/{study_id}/queue", response_class=HTMLResponse)
def study_queue_fragment(request: Request, study_id: int):
    """HTMX polls this fragment, so the queue and leaderboard refresh without JS."""
    detail = service.study_detail(study_id, _sched().queue_positions())
    return templates.TemplateResponse(
        request, "_queue.html", {**detail, "health": healthz()}
    )


@app.get("/runs/{run_id}/view", response_class=HTMLResponse)
def run_view(request: Request, run_id: int):
    try:
        detail = service.run_detail(run_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return templates.TemplateResponse(
        request, "run.html", {**detail, "health": healthz(), "nav": "studies"}
    )


@app.post("/studies/{study_id}/repair-dataset")
def repair_dataset(study_id: int, payload: DatasetRepair):
    try:
        dataset = service.repair_study_dataset(study_id, payload.strategy)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"dataset_id": dataset.id, "status": dataset.status}


@app.post("/ui/studies/{study_id}/repair-dataset")
def ui_repair_dataset(study_id: int, strategy: str = Form(...)):
    try:
        service.repair_study_dataset(study_id, strategy)
    except (ValueError, OSError) as exc:
        return RedirectResponse(
            f"/studies/{study_id}/view?error={quote(str(exc))}", status_code=303,
        )
    return RedirectResponse(f"/studies/{study_id}/view", status_code=303)
