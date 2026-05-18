from django.urls import path

from . import views


app_name = "dashboard"

urlpatterns = [
    path("", views.home, name="home"),
    path("jobs/<str:job_id>/", views.job_detail, name="job_detail"),
    path("jobs/<str:job_id>/poll/", views.job_poll, name="job_poll"),
    path("jobs/<str:job_id>/media/", views.job_media, name="job_media"),
]
