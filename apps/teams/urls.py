from django.urls import path

from . import views

app_name = "teams"

urlpatterns = [
    path("", views.create_team, name="create"),
    path("<uuid:public_id>/edit/", views.edit_team, name="edit"),
]
