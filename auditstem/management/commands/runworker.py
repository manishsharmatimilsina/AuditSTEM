import time
from django.core.management.base import BaseCommand
from django.db import close_old_connections
from auditstem.models import Job
from auditstem.worker import process_job

class Command(BaseCommand):
    help = 'Run the portable durable local scientific worker (no Redis required).'
    def add_arguments(self, parser):
        parser.add_argument('--once', action='store_true')
        parser.add_argument('--poll', type=float, default=1.0)
    def handle(self, *args, **options):
        self.stdout.write('AuditSTEM scientific worker ready. Ctrl+C to stop.')
        try:
            while True:
                close_old_connections()
                job = Job.objects.filter(status='queued').order_by('created_at').first()
                if job:
                    self.stdout.write(f'Running {job.kind} job {job.pk}')
                    process_job(job.pk)
                elif options['once']:
                    return
                else:
                    time.sleep(max(.1, options['poll']))
        except KeyboardInterrupt:
            self.stdout.write('Worker stopped.')
