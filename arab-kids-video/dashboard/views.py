import mimetypes
from urllib.parse import quote, unquote

from django.http import FileResponse, Http404, HttpResponseBadRequest, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse

from .artifact_paths import is_allowed_artifact_relative
from .forms import StartJobForm
from .job_runner import BASE_DIR, artifact_abs_path, create_job, get_job, get_job_meta, list_jobs


def _file_entry(rel: str) -> dict | None:
    path = artifact_abs_path(rel)
    try:
        path.relative_to(BASE_DIR.resolve())
    except ValueError:
        return None
    if not path.is_file():
        return None
    stat = path.stat()
    return {
        "rel": rel,
        "mtime": int(stat.st_mtime),
        "size": stat.st_size,
    }


def _enrich_artifacts(job_id: str, artifacts: dict) -> dict:
    """Attach cache-busting query and media URL for each artifact file."""
    out: dict[str, list[dict]] = {}
    for key, rel_list in artifacts.items():
        rows: list[dict] = []
        for rel in rel_list:
            meta = _file_entry(rel)
            if not meta:
                continue
            rows.append(
                {
                    **meta,
                    "media_url": (
                        reverse("dashboard:job_media", kwargs={"job_id": job_id})
                        + "?path="
                        + quote(rel, safe="")
                        + f"&v={meta['mtime']}"
                    ),
                }
            )
        out[key] = rows
    return out


def home(request):
    if request.method == "POST":
        form = StartJobForm(request.POST)
        if form.is_valid():
            job_id = create_job(form.cleaned_data["topics"])
            return redirect("dashboard:job_detail", job_id=job_id)
    else:
        form = StartJobForm()
    jobs = list_jobs()
    return render(request, "dashboard/home.html", {"form": form, "jobs": jobs})


def job_detail(request, job_id: str):
    job = get_job(job_id)
    if not job:
        raise Http404("Job not found")
    topics = set(job.get("topics") or [])
    artifacts_safe = _artifacts_for_topics_only(job.get("artifacts") or {}, topics)
    media = _enrich_artifacts(job_id, artifacts_safe)
    return render(
        request,
        "dashboard/job_detail.html",
        {
            "job": job,
            "poll_url": reverse("dashboard:job_poll", kwargs={"job_id": job_id}),
            "media_preview": media,
            "topics_list": sorted(topics),
        },
    )


def _artifacts_for_topics_only(artifacts: dict, topics: set[str]) -> dict:
    """Drop any paths not strictly under job topics (defense in depth)."""
    cleaned: dict[str, list[str]] = {}
    for key, rels in artifacts.items():
        cleaned[key] = [r for r in rels if is_allowed_artifact_relative(r.replace("\\", "/"), topics)]
    return cleaned


def job_poll(request, job_id: str):
    if request.method != "GET":
        return HttpResponseBadRequest("GET only")
    job = get_job(job_id)
    if not job:
        raise Http404("Job not found")
    topics = set(job.get("topics") or [])
    artifacts_safe = _artifacts_for_topics_only(job.get("artifacts") or {}, topics)
    media = _enrich_artifacts(job_id, artifacts_safe)
    response = JsonResponse(
        {
            "job_id": job.get("job_id"),
            "status": job.get("status"),
            "pid": job.get("pid"),
            "topics": job.get("topics"),
            "created_at": job.get("created_at"),
            "finished_at": job.get("finished_at"),
            "return_code": job.get("return_code"),
            "log_text": job.get("log_text", ""),
            "artifacts": media,
        }
    )
    response["Cache-Control"] = "no-store"
    return response


def job_media(request, job_id: str):
    """Serve a single artifact file if it belongs to the job's topics."""
    if request.method != "GET":
        return HttpResponseBadRequest("GET only")
    job = get_job_meta(job_id)
    if not job:
        raise Http404("Job not found")
    raw = request.GET.get("path", "")
    rel = unquote(raw).replace("\\", "/").lstrip("/")
    topics = set(job.get("topics") or [])
    if not is_allowed_artifact_relative(rel, topics):
        return HttpResponseBadRequest("Invalid path")

    full = artifact_abs_path(rel)
    try:
        full.relative_to(BASE_DIR.resolve())
    except ValueError:
        return HttpResponseBadRequest("Invalid path")
    if not full.is_file():
        raise Http404("File not found")

    content_type, _ = mimetypes.guess_type(str(full))
    resp = FileResponse(full.open("rb"), content_type=content_type or "application/octet-stream")
    resp["Cache-Control"] = "public, max-age=3600"
    return resp
