from celery import shared_task

@shared_task
def execute_job(job_id):
    from .worker import process_job
    return process_job(job_id)
