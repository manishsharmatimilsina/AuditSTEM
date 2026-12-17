import json
import secrets
from pathlib import Path
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand
from auditstem.services import import_sample, install_bundled_checkpoint

class Command(BaseCommand):
    help='Create a local researcher account, import audited sample data and register the bundled trained model.'
    def add_arguments(self,parser):
        parser.add_argument('--username',default='researcher')
    def handle(self,*args,**options):
        user,created=get_user_model().objects.get_or_create(username=options['username'])
        if created:
            password=secrets.token_urlsafe(15)
            user.set_password(password);user.save()
            credentials=settings.BASE_DIR/'.local-credentials'
            credentials.write_text(f'username={user.username}\npassword={password}\n',encoding='utf-8')
            self.stdout.write(f'Local credentials saved to {credentials.name}; no password is printed.')
        checkpoint=install_bundled_checkpoint()
        dataset=import_sample(user)
        self.stdout.write(f'Ready: {dataset.images.count()} images; trained model {checkpoint.pk if checkpoint else "not bundled"}.')
