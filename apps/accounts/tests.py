from django.contrib.auth import get_user_model
from django.core import mail
from django.test import TestCase, override_settings
from django.urls import reverse

User = get_user_model()


class AccountsViewsTests(TestCase):
    def setUp(self):
        self.password = "StrongPass!9876"
        self.user = User.objects.create_user(
            username="analyst1",
            email="analyst1@example.com",
            password=self.password,
            is_active=True,
        )

    def test_login_page_renders(self):
        resp = self.client.get(reverse("accounts:login"))
        self.assertEqual(resp.status_code, 200)

    def test_login_and_logout_flow(self):
        resp = self.client.post(
            reverse("accounts:login"),
            {"email": "analyst1@example.com", "password": self.password},
        )
        self.assertEqual(resp.status_code, 302)
        self.assertIn("_auth_user_id", self.client.session)

        resp_profile = self.client.get(reverse("accounts:profile"))
        self.assertEqual(resp_profile.status_code, 200)

        resp_logout = self.client.get(reverse("accounts:logout"))
        self.assertEqual(resp_logout.status_code, 302)
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_profile_requires_authentication(self):
        resp = self.client.get(reverse("accounts:profile"))
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/accounts/login/", resp["Location"])

    @override_settings(EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend")
    def test_register_creates_inactive_user_and_sends_email(self):
        resp = self.client.post(
            reverse("accounts:register"),
            {
                "username": "newcoach",
                "email": "newcoach@example.com",
                "password": "UniquePassword!456",
                "confirm_password": "UniquePassword!456",
            },
        )
        self.assertEqual(resp.status_code, 302)
        created = User.objects.get(email="newcoach@example.com")
        self.assertFalse(created.is_active)
        self.assertEqual(len(mail.outbox), 1)
