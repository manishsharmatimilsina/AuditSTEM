from django.urls import path
from . import views

urlpatterns=[
    path('',views.dashboard,name='dashboard'),path('datasets/',views.datasets,name='datasets'),
    path('datasets/<int:pk>/',views.dataset_detail,name='dataset_detail'),
    path('experiments/<int:pk>/',views.experiment_detail,name='experiment_detail'),
    path('training/',views.training,name='training'),path('copilot/',views.copilot,name='copilot'),
    path('api/dashboard/',views.api_dashboard),path('api/datasets/',views.api_datasets),
    path('api/datasets/import-sample/',views.api_import_sample),path('api/datasets/<int:pk>/',views.api_dataset),
    path('api/frames/<int:pk>/preview/',views.frame_preview),path('api/experiments/',views.api_experiments),
    path('api/experiments/<int:pk>/',views.api_experiment),path('api/experiments/<int:pk>/reference/',views.reference),
    path('api/experiments/<int:pk>/report/',views.report),path('api/experiments/<int:pk>/export/',views.export),
    path('api/jobs/',views.api_jobs),path('api/jobs/<int:pk>/',views.api_job),path('api/jobs/<int:pk>/cancel/',views.api_cancel),
    path('api/training/',views.api_training),path('api/checkpoints/',views.api_checkpoints),
    path('api/runs/<int:pk>/artifacts/<str:key>/',views.artifact),path('api/runs/<int:pk>/reviews/',views.api_reviews),
    path('api/chat/',views.api_chat),path('api/settings/',views.api_settings),path('api/health/',views.api_health),
]
