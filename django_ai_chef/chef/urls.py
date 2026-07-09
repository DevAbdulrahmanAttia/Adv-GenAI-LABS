from django.urls import path

from .views import chef_home

urlpatterns = [
    path("", chef_home, name="chef_home"),
]
