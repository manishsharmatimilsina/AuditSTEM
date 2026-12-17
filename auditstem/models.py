from django.conf import settings
from django.db import models

class Dataset(models.Model):
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    name = models.CharField(max_length=180)
    source = models.CharField(max_length=250, default='Uploaded images')
    revision = models.CharField(max_length=100, blank=True)
    is_sample = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

class Frame(models.Model):
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE, related_name='images')
    name = models.CharField(max_length=200)
    image_path = models.TextField()
    annotation_path = models.TextField(blank=True)
    sha256 = models.CharField(max_length=64)
    width = models.PositiveIntegerField()
    height = models.PositiveIntegerField()
    annotation_count = models.PositiveIntegerField(default=0)
    split = models.CharField(max_length=20, default='unassigned')
    created_at = models.DateTimeField(auto_now_add=True)

class Checkpoint(models.Model):
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.CASCADE)
    name = models.CharField(max_length=200)
    path = models.TextField()
    sha256 = models.CharField(max_length=64, blank=True)
    metrics = models.JSONField(default=dict)
    config = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

class Experiment(models.Model):
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE)
    frame = models.ForeignKey(Frame, on_delete=models.CASCADE)
    checkpoint = models.ForeignKey(Checkpoint, null=True, blank=True, on_delete=models.SET_NULL)
    name = models.CharField(max_length=200)
    status = models.CharField(max_length=20, default='queued')
    mode = models.CharField(max_length=20, default='benchmark')
    config = models.JSONField(default=dict)
    error = models.TextField(blank=True)
    reference_revealed = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

class Run(models.Model):
    experiment = models.ForeignKey(Experiment, on_delete=models.CASCADE, related_name='runs')
    method = models.CharField(max_length=30)
    fraction = models.FloatField()
    seed = models.PositiveIntegerField(default=125)
    status = models.CharField(max_length=20, default='queued')
    result = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

class Job(models.Model):
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    experiment = models.ForeignKey(Experiment, null=True, blank=True, on_delete=models.CASCADE, related_name='jobs')
    kind = models.CharField(max_length=20)
    status = models.CharField(max_length=20, default='queued', db_index=True)
    progress = models.FloatField(default=0)
    message = models.TextField(default='Waiting for scientific worker')
    payload = models.JSONField(default=dict)
    result = models.JSONField(default=dict)
    error = models.TextField(blank=True)
    cancel_requested = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

class Review(models.Model):
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    run = models.ForeignKey(Run, on_delete=models.CASCADE)
    detection_index = models.PositiveIntegerField()
    decision = models.CharField(max_length=25)
    note = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

class ChatMessage(models.Model):
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    role = models.CharField(max_length=20)
    content = models.TextField()
    mode = models.CharField(max_length=30, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
