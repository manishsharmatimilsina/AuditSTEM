from django.contrib import admin
from .models import Dataset, Frame, Experiment, Run, Job, Checkpoint, Review
for model in (Dataset, Frame, Experiment, Run, Job, Checkpoint, Review):
    admin.site.register(model)
