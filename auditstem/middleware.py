"""Open the local workspace without a sign-in page."""
from django.conf import settings
from django.contrib.auth import get_user_model


class OpenAccessMiddleware:
    """Use the demo account for visitors on this computer. Set AUDITSTEM_OPEN=0 to require sign-in."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        local = request.META.get('REMOTE_ADDR') in ('127.0.0.1', '::1')
        if settings.OPEN_ACCESS and local and not request.user.is_authenticated:
            user = get_user_model().objects.filter(username='researcher', is_active=True, is_staff=False).first()
            if user:
                request.user = user
        return self.get_response(request)
